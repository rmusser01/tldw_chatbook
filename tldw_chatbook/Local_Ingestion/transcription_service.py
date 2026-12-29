# transcription_service.py
"""
Unified transcription service for tldw_chatbook.
Supports multiple transcription backends including faster-whisper, Qwen2Audio, etc.
"""

import functools
import importlib.util
import json
import os
import subprocess
import tempfile
import time
import sys
import threading
import io
import wave
import weakref
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Callable
from types import SimpleNamespace
from loguru import logger
import requests

# Fix for multiprocessing issues in some environments
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

# Optional numpy import
try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    np = None
    logger.warning(
        "numpy not available. Some audio processing features will be limited. Install with: pip install numpy"
    )

# Local imports
from ..config import get_cli_setting
from ..STT.legacy_bridge import LegacyTranscriptionBridge
from ..STT.contracts import BufferAudioSource
from ..STT.dispatch_coordinator import (
    DictationCaptureHandle,
    LocalSTTDispatchCoordinator,
)
from ..STT.parakeet_sources import ParakeetSourceKey, ParakeetSourceService
from ..STT.executor_worker import ResidentBufferRuntime
from ..Utils.path_validation import validate_path_simple
from .parakeet_v2_artifact import active_managed_parakeet_v2_dir
from .parakeet_v2_installer import (
    PARAKEET_V2_REPOSITORY,
    PARAKEET_V2_REVISION,
    VERIFICATION_RECEIPT,
    parakeet_v2_install_dir,
    verify_parakeet_v2_bundle,
)
from .stt_batch_routing import (
    BatchSTTRoutingError,
    PARAKEET_V2_MODEL,
    PARAKEET_V3_MODEL,
    resolve_batch_stt_route,
)

_VERIFICATION_RECEIPT_MAX_BYTES = 64 * 1024


def _has_known_parakeet_v2_receipt(model_dir: Path) -> bool:
    """Return whether bounded receipt metadata claims the curated v2 identity."""
    try:
        receipt_path = validate_path_simple(
            model_dir / VERIFICATION_RECEIPT,
            probe_existing=False,
        )
        if receipt_path.is_symlink() or not receipt_path.is_file():
            return False
        if receipt_path.stat().st_size > _VERIFICATION_RECEIPT_MAX_BYTES:
            return False
        with receipt_path.open("rb") as receipt_file:
            payload = receipt_file.read(_VERIFICATION_RECEIPT_MAX_BYTES + 1)
        if len(payload) > _VERIFICATION_RECEIPT_MAX_BYTES:
            return False
        receipt = json.loads(payload.decode("utf-8"))
    except (
        OSError,
        RecursionError,
        TypeError,
        UnicodeDecodeError,
        ValueError,
    ):
        return False
    return (
        isinstance(receipt, dict)
        and receipt.get("repository") == PARAKEET_V2_REPOSITORY
        and receipt.get("revision") == PARAKEET_V2_REVISION
    )


# Optional imports with graceful degradation
try:
    from faster_whisper import WhisperModel

    FASTER_WHISPER_AVAILABLE = True
except ImportError:
    WhisperModel = None
    FASTER_WHISPER_AVAILABLE = False
    logger.warning(
        "faster-whisper not available. Install with: pip install faster-whisper"
    )

try:
    ONNX_ASR_AVAILABLE = importlib.util.find_spec("onnx_asr") is not None
except (ImportError, ValueError, ModuleNotFoundError):
    ONNX_ASR_AVAILABLE = False


def _optional_module_available(module_name: str) -> bool:
    try:
        return (
            sys.platform == "darwin"
            and importlib.util.find_spec(module_name) is not None
        )
    except (AttributeError, ImportError, ValueError):
        return False


LIGHTNING_WHISPER_AVAILABLE = _optional_module_available("lightning_whisper_mlx")
PARAKEET_MLX_AVAILABLE = _optional_module_available("parakeet_mlx")
LightningWhisperMLX = None
parakeet_from_pretrained = None

# torch/transformers are heavy optional dependencies (torch alone pulls in
# ~500 transitive modules). Probe availability cheaply via find_spec instead
# of importing eagerly; the real `import torch`/`from transformers import
# ...` is deferred to _ensure_torch_import()/_ensure_qwen2audio_imports(),
# called only from the methods that actually need Qwen2Audio, NeMo
# parakeet/canary (which are torch-based), or device info.
torch = None
AutoProcessor = None
Qwen2AudioForConditionalGeneration = None
try:
    QWEN2AUDIO_AVAILABLE = (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )
except (ImportError, ValueError, ModuleNotFoundError):
    QWEN2AUDIO_AVAILABLE = False
if not QWEN2AUDIO_AVAILABLE:
    logger.warning(
        "Qwen2Audio not available. Install transformers and torch for Qwen2Audio support."
    )


def _ensure_torch_import() -> None:
    """Import torch on first actual use.

    Used by device queries (get_device_info) and the torch-based transcribe
    paths (Qwen2Audio, NeMo parakeet/canary). No-ops if torch isn't
    installed, matching the previous eager-import fallback (torch stays
    None).
    """
    global torch
    if torch is not None:
        return
    try:
        import torch as _torch

        torch = _torch
    except ImportError:
        pass


def _ensure_qwen2audio_imports() -> None:
    """Import transformers' Qwen2Audio classes (and torch) on first actual
    use, not just from importing this module.

    Raises:
        TranscriptionError: If the transformers/torch dependencies are not
            installed. Both callers are actual transcription attempts, so a
            clear failure here beats proceeding with ``None`` classes and
            crashing later with an opaque ``TypeError``.
    """
    global AutoProcessor, Qwen2AudioForConditionalGeneration
    _ensure_torch_import()
    if AutoProcessor is not None:
        return
    try:
        from transformers import (
            AutoProcessor as _AutoProcessor,
            Qwen2AudioForConditionalGeneration as _Qwen2AudioForConditionalGeneration,
        )

        AutoProcessor = _AutoProcessor
        Qwen2AudioForConditionalGeneration = _Qwen2AudioForConditionalGeneration
    except ImportError as e:
        raise TranscriptionError(
            "Qwen2Audio dependencies not installed. "
            "Install with: pip install transformers torch"
        ) from e


try:
    import soundfile as sf

    SOUNDFILE_AVAILABLE = True
except ImportError:
    sf = None
    SOUNDFILE_AVAILABLE = False
    logger.warning("soundfile not available. Install with: pip install soundfile")

try:
    from scipy.io import wavfile

    SCIPY_AVAILABLE = True
except ImportError:
    wavfile = None
    SCIPY_AVAILABLE = False
    logger.warning(
        "scipy not available. Some audio processing features may be limited."
    )

try:
    import nemo.collections.asr as nemo_asr

    NEMO_AVAILABLE = True
except ImportError:
    nemo_asr = None
    NEMO_AVAILABLE = False
    logger.warning(
        "NeMo toolkit not available. Install with: pip install nemo-toolkit[asr]"
    )

# Using loguru logger imported above


# task-640: consolidated into tldw_chatbook.Utils.fd_protection (was
# duplicated verbatim here, in Embeddings/Embeddings_Lib.py, and in
# TTS/backends/higgs.py). Re-exported under this name so existing
# `from tldw_chatbook.Local_Ingestion.transcription_service import
# protect_file_descriptors` call sites (including tests) keep working
# unchanged.
from ..Utils.fd_protection import protect_file_descriptors  # noqa: E402,F401


class TranscriptionError(Exception):
    """Base exception for transcription errors."""

    pass


def _ensure_lightning_whisper_mlx_import():
    global LIGHTNING_WHISPER_AVAILABLE, LightningWhisperMLX
    if LightningWhisperMLX is not None:
        return LightningWhisperMLX
    if not LIGHTNING_WHISPER_AVAILABLE:
        raise TranscriptionError("lightning-whisper-mlx is not installed")
    try:
        from ..Utils.optional_deps import require_dependency

        module = require_dependency("lightning_whisper_mlx")
        LightningWhisperMLX = module.LightningWhisperMLX
    except Exception as exc:
        LIGHTNING_WHISPER_AVAILABLE = False
        raise TranscriptionError("lightning-whisper-mlx could not be loaded") from exc
    return LightningWhisperMLX


def _ensure_parakeet_mlx_import():
    global PARAKEET_MLX_AVAILABLE, parakeet_from_pretrained
    if parakeet_from_pretrained is not None:
        return parakeet_from_pretrained
    if not PARAKEET_MLX_AVAILABLE:
        raise TranscriptionError("parakeet-mlx is not installed")
    try:
        from ..Utils.optional_deps import require_dependency

        module = require_dependency("parakeet_mlx")
        parakeet_from_pretrained = module.from_pretrained
    except Exception as exc:
        PARAKEET_MLX_AVAILABLE = False
        raise TranscriptionError("parakeet-mlx could not be loaded") from exc
    return parakeet_from_pretrained


def _load_parakeet_mlx_from_dir(directory: Path, dtype: Any) -> Any:
    """Load an installed model with parakeet-mlx's own local branch.

    ``from_pretrained`` tries the Hugging Face hub before a local path; this
    runs only its local half (``from_config`` -> ``load_weights`` -> dtype
    cast), so a managed install never contacts the hub (TASK-33621.110.1).
    """
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from parakeet_mlx.utils import from_config

    with open(directory / "config.json", encoding="utf-8") as handle:
        model = from_config(json.load(handle))
    model.load_weights(str(directory / "model.safetensors"))
    cast = [
        (key, value.astype(dtype)) for key, value in tree_flatten(model.parameters())
    ]
    model.update(tree_unflatten(cast))
    # Materialize now: once its lease is released nothing may still read the files.
    mx.eval(model.parameters())
    return model


# Longer than the closures inside words, so a chunk ends between words.
_CHUNK_PAUSE_SECONDS = 0.3


def _pause_chunk_spans(
    audio: Any, sample_rate: int, chunk_duration: float, search_duration: float
) -> list[tuple[int, int]]:
    """Plan the sample ranges to transcribe separately, without overlap.

    Args:
        audio: Samples, optionally with a channel axis after the time axis.
        sample_rate: Samples per second.
        chunk_duration: Longest chunk in seconds.
        search_duration: Each chunk ends at the centre of the quietest 300 ms in
            its last ``search_duration`` seconds; 0 cuts at the full length.

    Returns:
        Adjacent ``(start, end)`` sample ranges that cover all of ``audio``.
    """
    chunk = max(1, int(min(chunk_duration * sample_rate, len(audio))))
    # Searching at most half a chunk keeps every chunk at least half full.
    search = int(min(search_duration * sample_rate, chunk // 2))
    window = min(max(1, int(_CHUNK_PAUSE_SECONDS * sample_rate)), search)
    spans, start = [], 0
    while len(audio) - start > chunk:
        end = start + chunk
        if search:
            tail = np.square(np.asarray(audio[end - search : end], dtype=np.float64))
            power = np.cumsum(tail.reshape(search, -1).sum(axis=1))
            energy = power[window - 1 :] - np.concatenate(([0.0], power[:-window]))
            # Reversed, so the last of several equally quiet points wins.
            quietest = len(energy) - 1 - int(np.argmin(energy[::-1]))
            end += quietest + window // 2 - search
        spans.append((start, end))
        start = end
    return [*spans, (start, len(audio))]


def _parakeet_mlx_in_use(method: Callable[..., Any]) -> Callable[..., Any]:
    """Count a parakeet-mlx transcription so Backup never drops its model."""

    @functools.wraps(method)
    def counted(self, *args, **kwargs):
        with self._parakeet_mlx_model_lock:
            self._parakeet_mlx_in_flight += 1
        try:
            return method(self, *args, **kwargs)
        finally:
            with self._parakeet_mlx_model_lock:
                self._parakeet_mlx_in_flight -= 1
                self._close_retired_parakeet_mlx_leases()

    return counted


class ConversionError(TranscriptionError):
    """Error during audio format conversion."""

    pass


def _handle_progress_callback_error(e: Exception) -> None:
    """Handle errors from progress callbacks.

    Re-raises cancellation errors, logs and ignores others.
    """
    # Import here to avoid circular imports
    from ..Local_Ingestion.audio_processing import AudioTranscriptionError

    # Re-raise cancellation errors
    if isinstance(e, AudioTranscriptionError) or "cancelled by user" in str(e).lower():
        raise e  # Re-raise cancellation to outer handler

    # Log and ignore other errors
    logger.warning(f"Progress callback error (ignored): {e}")


def _openai_key_for_endpoint(api_endpoint: str) -> str:
    """The OpenAI provider's key, for a remote-whisper endpoint at https://api.openai.com.

    TASK-34100.13: setup's cloud dictation choice reuses the key the user
    already gave the OpenAI provider instead of storing a second copy under
    ``[transcription.remote_whisper]``. The key is the one Console's own
    readiness resolves (``provider_readiness.resolve_provider_credential``
    over the loaded ``[api_settings.openai]``, which carries a legacy ``[API]
    openai_api_key`` already), so a ``credential_source`` or a named
    ``api_key_env_var`` decides here too (review R2). Any other endpoint gets
    nothing, and neither does plain http (review F6); nor does any endpoint
    when the OpenAI provider itself points at another host (its
    ``api_base_url`` or an alias; pre-merge review 2026-11-12), because its key
    was then issued for that host. A key is never sent to a host it was not
    issued for, or in clear text.

    Args:
        api_endpoint: The configured remote-whisper URL.

    Returns:
        The key, or "" when the endpoint is not OpenAI's over https, the
        OpenAI provider's own endpoint is not OpenAI's, or no key resolves.
    """
    from ..Chat.console_provider_endpoints import (
        is_openai_https_url,
        openai_settings_send_to_openai,
    )
    from ..Chat.provider_readiness import resolve_provider_credential
    from ..config import ProviderSettingsError, load_settings, provider_settings_for_key

    if not is_openai_https_url(api_endpoint):
        return ""
    try:
        table = provider_settings_for_key(load_settings().get("api_settings"), "openai")
    except ProviderSettingsError:
        return ""
    if not openai_settings_send_to_openai(table):
        return ""
    return resolve_provider_credential("openai", table, environ=os.environ)[0] or ""


class _LegacyTranscriptionBackend:
    """Unified service for audio transcription with multiple backend support."""

    def __init__(self):
        """Initialize the transcription service."""
        logger.info("Initializing TranscriptionService...")

        # Determine default provider based on platform and availability
        default_provider_fallback = "faster-whisper"
        if sys.platform == "darwin":
            if PARAKEET_MLX_AVAILABLE:
                default_provider_fallback = "parakeet-mlx"
            elif LIGHTNING_WHISPER_AVAILABLE:
                default_provider_fallback = "lightning-whisper-mlx"

        # Set appropriate default model based on provider
        default_model = "base"
        if default_provider_fallback == "parakeet-mlx":
            default_model = "mlx-community/parakeet-tdt-0.6b-v2"

        self.config = {
            "default_provider": get_cli_setting(
                "transcription.default_provider", default_provider_fallback
            )
            or default_provider_fallback,
            "default_model": get_cli_setting(
                "transcription.default_model", default_model
            )
            or default_model,
            "default_language": get_cli_setting("transcription.default_language", "en")
            or "en",
            "default_source_language": get_cli_setting(
                "transcription.default_source_language", ""
            )
            or "",
            "default_target_language": get_cli_setting(
                "transcription.default_target_language", ""
            )
            or "",
            "device": get_cli_setting("transcription.device", "cpu") or "cpu",
            "compute_type": get_cli_setting("transcription.compute_type", "int8")
            or "int8",
            "parakeet_onnx_model_dir": get_cli_setting(
                "transcription.parakeet_onnx_model_dir", ""
            )
            or "",
            "chunk_length_seconds": get_cli_setting(
                "transcription.chunk_length_seconds", 40.0
            )
            or 40.0,
        }

        logger.debug(f"Transcription service configuration: {self.config}")

        # Model cache and thread safety
        self._model_cache = {}
        self._model_cache_lock = threading.RLock()
        logger.debug(
            "Initialized empty model cache for faster-whisper models with thread safety"
        )

        # Qwen2Audio models (lazy loaded)
        self._qwen_processor = None
        self._qwen_model = None
        logger.debug("Qwen2Audio models will be lazy-loaded on first use")

        # Parakeet/NeMo models (lazy loaded)
        self._parakeet_model = None
        logger.debug("Parakeet model will be lazy-loaded on first use")

        # Canary model (lazy loaded)
        self._canary_model = None
        self._canary_decoding = None
        logger.debug("Canary model will be lazy-loaded on first use")

        # Lightning Whisper MLX model (lazy loaded, macOS only)
        self._lightning_whisper_model = None
        self._lightning_whisper_model_lock = threading.RLock()
        self._lightning_whisper_config = {
            "batch_size": get_cli_setting("transcription.lightning_batch_size", 12)
            or 12,
            "quant": get_cli_setting(
                "transcription.lightning_quant", None
            ),  # None, '4bit', '8bit'
        }
        if LIGHTNING_WHISPER_AVAILABLE:
            logger.debug("Lightning Whisper MLX model will be lazy-loaded on first use")

        # Parakeet MLX model (lazy loaded, macOS only)
        self._parakeet_mlx_model = None
        # The managed artifact lease held while that model is resident, and
        # what keeps Backup from dropping it (in-flight calls, capture holds).
        self._parakeet_mlx_lease = None
        self._parakeet_mlx_in_flight = 0
        self._speech_model_holds: list[str] = []
        # Leases of replaced models a call or claim may still be using.
        self._retired_parakeet_mlx_leases: list[Any] = []
        self._parakeet_mlx_model_lock = threading.RLock()
        self._parakeet_mlx_config = {
            "model": get_cli_setting(
                "transcription.parakeet_model", "mlx-community/parakeet-tdt-0.6b-v2"
            )
            or "mlx-community/parakeet-tdt-0.6b-v2",
            "precision": get_cli_setting("transcription.parakeet_precision", "bf16")
            or "bf16",
            "attention_type": get_cli_setting(
                "transcription.parakeet_attention", "local"
            )
            or "local",
            "chunk_duration": get_cli_setting(
                "transcription.parakeet_chunk_duration", 120.0
            )
            or 120.0,
            "overlap_duration": get_cli_setting(
                "transcription.parakeet_overlap_duration", 15.0
            )
            or 15.0,  # how far back from a chunk's end to look for a pause
            "auto_chunk_threshold": get_cli_setting(
                "transcription.parakeet_auto_chunk_threshold", 600.0
            )
            or 600.0,
        }
        if PARAKEET_MLX_AVAILABLE:
            logger.debug("Parakeet MLX model will be lazy-loaded on first use")

        # Log available providers on initialization
        available_providers = self.get_available_providers()
        logger.info(
            f"TranscriptionService initialized with {len(available_providers)} available providers"
        )

        # Initialize diarization service (lazy loaded)
        self._diarization_service = None
        self._diarization_lock = threading.RLock()

    def cleanup(self):
        """Clean up resources held by the transcription service."""
        logger.info("Cleaning up TranscriptionService resources")

        # Clear model cache
        with self._model_cache_lock:
            for cache_key, model in self._model_cache.items():
                logger.debug(f"Releasing model from cache: {cache_key}")
                # Models should be garbage collected when references are cleared
            self._model_cache.clear()

        # Clear other models
        self._qwen_model = None
        self._qwen_processor = None
        self._parakeet_model = None
        self._canary_model = None
        self._canary_decoding = None
        with self._parakeet_mlx_model_lock:
            self._parakeet_mlx_model = None
            lease, self._parakeet_mlx_lease = self._parakeet_mlx_lease, None
            retired, self._retired_parakeet_mlx_leases = (
                self._retired_parakeet_mlx_leases,
                [],
            )
            failures: list[Exception] = []
            for old in [lease, *retired]:
                if old is None:
                    continue
                try:
                    old.close()
                except Exception as error:  # noqa: BLE001 - reraised below
                    # Still held and retryable: keep it queued.
                    self._retired_parakeet_mlx_leases.append(old)
                    failures.append(error)
            if failures:
                raise failures[0]
        if hasattr(self, "_lightning_whisper_model"):
            self._lightning_whisper_model = None

        logger.info("TranscriptionService cleanup complete")

    def transcribe(
        self,
        audio_path: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        source_lang: Optional[str] = None,  # Explicit source language
        target_lang: Optional[str] = None,  # Translation target language
        vad_filter: bool = False,
        diarize: bool = False,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        batch_route_resolved: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Transcribe audio file using specified provider.

        Args:
            audio_path: Path to audio file
            provider: Transcription provider ('faster-whisper', 'qwen2audio', 'parakeet', 'canary')
            model: Model name/size
            language: Language code (for backward compatibility)
            source_lang: Explicit source language for transcription
            target_lang: Target language for translation (if supported)
            batch_route_resolved: Preserve the already-normalized batch language
                and target instead of applying configured language defaults.
            vad_filter: Apply voice activity detection
            diarize: Perform speaker diarization to identify different speakers
            progress_callback: Optional callback for progress updates (progress: 0-100, status: str, data: dict)

        Returns:
            Dict with 'text' and 'segments' keys
        """
        try:
            audio_path = str(validate_path_simple(audio_path, require_exists=True))
        except ValueError as exc:
            raise TranscriptionError("Invalid audio file path") from exc

        provider = provider or self.config["default_provider"]

        # Handle provider-specific default models
        if not model and provider != "parakeet-onnx":
            if provider == "parakeet-mlx":
                model = "mlx-community/parakeet-tdt-0.6b-v2"
            elif provider == "qwen2audio":
                model = "Qwen2-Audio-7B-Instruct"
            else:
                model = self.config["default_model"]
        if provider == "parakeet-onnx":
            target_language_alias = kwargs.pop("target_language", None)
            source_lang = source_lang or language or "en"
            target_lang = (
                target_lang if target_lang is not None else target_language_alias
            )
        elif batch_route_resolved:
            source_lang = source_lang or language or "en"
        else:
            # Handle source language - prefer explicit source_lang over language param
            source_lang = (
                source_lang
                or self.config["default_source_language"]
                or language
                or self.config["default_language"]
            )
            # Handle target language
            target_lang = target_lang or self.config["default_target_language"] or None
        # For backward compatibility, set language to source_lang if not specified
        language = language or source_lang

        logger.info(
            f"Starting transcription with provider={provider}, model={model}, source_lang={source_lang}, target_lang={target_lang}"
        )
        logger.debug(
            f"Audio path: {audio_path}, VAD filter: {vad_filter}, Diarize: {diarize}"
        )
        logger.debug(f"Additional kwargs: {kwargs}")

        # Convert to WAV if needed
        logger.debug(f"Checking if audio format conversion needed for: {audio_path}")
        wav_path = self._ensure_wav_format(audio_path)
        if wav_path != audio_path:
            logger.info(f"Converted audio to WAV format: {audio_path} -> {wav_path}")

        try:
            logger.info(f"Starting transcription with {provider} provider")
            transcription_start_time = time.time()

            if provider == "parakeet-onnx":
                result = self._transcribe_with_parakeet_onnx(
                    wav_path,
                    model,
                    source_lang,
                    target_language=target_lang,
                    progress_callback=progress_callback,
                    **kwargs,
                )
            elif provider == "parakeet-mlx":
                if not PARAKEET_MLX_AVAILABLE:
                    if sys.platform != "darwin":
                        logger.error(
                            "[TRANSCRIPTION] parakeet-mlx is only available on macOS (Apple Silicon)"
                        )
                        raise ValueError(
                            "parakeet-mlx is only available on macOS (Apple Silicon)"
                        )
                    else:
                        logger.error("[TRANSCRIPTION] parakeet-mlx is not installed")
                        raise ValueError(
                            "parakeet-mlx is not installed. Install with: pip install parakeet-mlx"
                        )
                else:
                    try:
                        logger.info(
                            "[TRANSCRIPTION] Attempting transcription with parakeet-mlx"
                        )
                        result = self._transcribe_with_parakeet_mlx(
                            wav_path,
                            model,
                            source_lang,
                            progress_callback=progress_callback,
                            **kwargs,
                        )
                    except (TranscriptionError, TimeoutError, Exception) as e:
                        logger.error(
                            f"[TRANSCRIPTION] Parakeet MLX failed: {type(e).__name__}: {str(e)}"
                        )
                        raise
            elif provider == "lightning-whisper-mlx":
                if not LIGHTNING_WHISPER_AVAILABLE:
                    if sys.platform != "darwin":
                        raise ValueError(
                            "lightning-whisper-mlx is only available on macOS (Apple Silicon)"
                        )
                    else:
                        raise ValueError(
                            "lightning-whisper-mlx is not installed. Install with: pip install lightning-whisper-mlx"
                        )
                result = self._transcribe_with_lightning_whisper_mlx(
                    wav_path,
                    model,
                    source_lang,
                    target_lang,
                    progress_callback=progress_callback,
                    **kwargs,
                )
            elif provider == "faster-whisper":
                if not FASTER_WHISPER_AVAILABLE:
                    raise ValueError(
                        "faster-whisper is not installed. Install with: pip install faster-whisper"
                    )
                result = self._transcribe_with_faster_whisper(
                    wav_path,
                    model or self.config["default_model"],
                    language,
                    vad_filter,
                    source_lang,
                    target_lang,
                    progress_callback=progress_callback,
                    **kwargs,
                )
            elif provider == "qwen2audio":
                if not QWEN2AUDIO_AVAILABLE:
                    raise ValueError(
                        "Qwen2Audio is not installed. Install transformers and torch for Qwen2Audio support"
                    )
                result = self._transcribe_with_qwen2audio(
                    wav_path, progress_callback=progress_callback, **kwargs
                )
            elif provider == "parakeet":
                if not NEMO_AVAILABLE:
                    raise ValueError(
                        "NeMo toolkit is not installed. Install with: pip install nemo-toolkit[asr]"
                    )
                result = self._transcribe_with_parakeet(
                    wav_path,
                    model,
                    source_lang,
                    progress_callback=progress_callback,
                    **kwargs,
                )
            elif provider == "canary":
                if not NEMO_AVAILABLE:
                    raise ValueError(
                        "NeMo toolkit is not installed. Install with: pip install nemo-toolkit[asr]"
                    )
                result = self._transcribe_with_canary(
                    wav_path,
                    model,
                    source_lang,
                    target_lang,
                    progress_callback=progress_callback,
                    **kwargs,
                )
            elif provider == "remote-whisper":
                result = self._transcribe_with_remote_whisper(
                    wav_path,
                    model,
                    source_lang,
                    progress_callback=progress_callback,
                    **kwargs,
                )
            else:
                available = self.get_available_providers()
                raise ValueError(
                    f"Unknown or unavailable transcription provider: {provider}. Available providers: {', '.join(available)}"
                )

            transcription_time = time.time() - transcription_start_time
            logger.info(f"Transcription completed in {transcription_time:.2f} seconds")
            logger.info(
                f"Result: {len(result.get('text', ''))} characters, {len(result.get('segments', []))} segments"
            )
            logger.debug(
                f"First 200 chars of transcription: {result.get('text', '')[:200]}..."
            )

            # Apply diarization if requested and segments exist
            if diarize and result.get("segments"):
                logger.info("Applying speaker diarization...")
                diarization_start_time = time.time()

                try:
                    # Load diarization service if needed
                    if self._diarization_service is None:
                        with self._diarization_lock:
                            if self._diarization_service is None:
                                logger.debug("Loading diarization service...")
                                from .diarization_service import DiarizationService

                                self._diarization_service = DiarizationService()

                    # Check if diarization is available
                    if not self._diarization_service.is_diarization_available():
                        logger.warning(
                            "Diarization requested but not available due to missing dependencies"
                        )
                        result["diarization_performed"] = False
                        result["diarization_error"] = (
                            "Missing dependencies for diarization"
                        )
                    else:
                        # Get number of speakers from kwargs if provided
                        num_speakers = kwargs.get("num_speakers")
                        kwargs.get("diarization_config", {})

                        # Perform diarization
                        diarization_result = self._diarization_service.diarize(
                            audio_path=wav_path,
                            transcription_segments=result["segments"],
                            num_speakers=num_speakers,
                            progress_callback=progress_callback,
                        )

                        # Update segments with speaker information
                        result["segments"] = diarization_result["segments"]
                        result["speakers"] = diarization_result["speakers"]
                        result["num_speakers"] = diarization_result["num_speakers"]
                        result["diarization_performed"] = True

                        diarization_time = time.time() - diarization_start_time
                        logger.info(
                            f"Diarization completed in {diarization_time:.2f} seconds"
                        )
                        logger.info(f"Identified {result['num_speakers']} speakers")

                except Exception as e:
                    logger.opt(exception=True).error(f"Diarization failed: {e}")
                    result["diarization_performed"] = False
                    result["diarization_error"] = str(e)
                    # Continue with transcription result even if diarization fails

            return result

        finally:
            # Clean up temporary WAV if created
            if wav_path != audio_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                    logger.debug(f"Cleaned up temporary WAV file: {wav_path}")
                except Exception as e:
                    logger.warning(
                        f"Failed to clean up temporary WAV file {wav_path}: {e}"
                    )

    def _transcribe_with_parakeet_onnx(
        self,
        audio_path: str,
        model: str | None,
        language: str,
        target_language: str | None = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe audio with a compatible local Parakeet INT8 model."""
        parakeet_model, selected_model, requested_language = (
            self._load_parakeet_onnx_model(
                model=model,
                language=language,
                target_language=target_language,
                model_dir=kwargs.get("model_dir"),
            )
        )

        if progress_callback:
            progress_callback(10, "Transcribing with Parakeet ONNX", None)

        text = parakeet_model.recognize(audio_path).strip()
        with wave.open(audio_path, "rb") as wav_file:
            duration = wav_file.getnframes() / wav_file.getframerate()

        if progress_callback:
            progress_callback(100, "Transcription complete", None)

        return self._parakeet_onnx_result(
            text,
            duration=duration,
            model=selected_model,
            requested_language=requested_language,
        )

    @staticmethod
    def _default_parakeet_v2_model_dir() -> str | None:
        """Managed-first fallback when no model directory was configured.

        TASK-1696: checked only when the caller passed no ``model_dir`` and
        ``transcription.parakeet_onnx_model_dir`` is unset. Order: the
        active managed Parakeet v2 artifact (via
        ``Model_Artifacts.service`` only -- never the async acquisition/HTTP
        layer, see ``parakeet_v2_artifact``'s module docstring), then the
        verified legacy ``.tldw-verified.json`` bundle. Either result is
        still run through this method's caller's own existing
        ``validate_path_simple``/required-files checks below, exactly like
        an explicitly configured directory is -- this only supplies a
        candidate path, it does not skip validation.

        Returns:
            A candidate model directory as text, or ``None`` if neither a
            managed nor a verified legacy bundle is available.
        """
        managed_dir = active_managed_parakeet_v2_dir()
        if managed_dir is not None:
            return str(managed_dir)
        legacy_dir = parakeet_v2_install_dir()
        if verify_parakeet_v2_bundle(legacy_dir):
            return str(legacy_dir)
        return None

    def _load_parakeet_onnx_model(
        self,
        *,
        model: str | None,
        language: str,
        target_language: str | None,
        model_dir: str | Path | None,
    ) -> tuple[Any, str, str]:
        """Validate and load a compatible local Parakeet INT8 model."""
        try:
            route = resolve_batch_stt_route(
                provider="parakeet-onnx",
                language=language,
                target_language=target_language,
            )
        except BatchSTTRoutingError as exc:
            raise TranscriptionError(str(exc)) from exc

        expected_model = route.model
        assert expected_model is not None
        selected_model = model or expected_model
        if selected_model != expected_model:
            raise TranscriptionError(
                f"Parakeet model {selected_model!r} is incompatible with requested "
                f"language {route.requested_language!r}; expected {expected_model!r}. "
                "Retry with faster-whisper."
            )

        if not ONNX_ASR_AVAILABLE:
            raise TranscriptionError(
                "parakeet-onnx is not installed. Install with: "
                "pip install 'onnx-asr[cpu]==0.12.0'"
            )

        model_dir = model_dir or self.config["parakeet_onnx_model_dir"]
        if not model_dir:
            model_dir = self._default_parakeet_v2_model_dir()
        if not model_dir:
            raise TranscriptionError(
                "parakeet-onnx requires an explicit existing local model directory "
                "via model_dir or transcription.parakeet_onnx_model_dir; "
                "no model will be downloaded automatically."
            )
        try:
            model_root = validate_path_simple(model_dir, require_exists=True)
        except ValueError as exc:
            raise TranscriptionError(
                "parakeet-onnx invalid local model directory; choose an existing "
                "local model folder. No model will be downloaded automatically."
            ) from exc
        if not model_root.is_dir():
            raise TranscriptionError(
                "parakeet-onnx requires an explicit existing local model directory "
                "via model_dir or transcription.parakeet_onnx_model_dir; "
                "no model will be downloaded automatically."
            )
        if selected_model == PARAKEET_V3_MODEL and _has_known_parakeet_v2_receipt(
            model_root
        ):
            raise TranscriptionError(
                "Selected Parakeet v3 cannot use a directory identified as "
                "Parakeet v2 by receipt metadata. "
                "Choose a Parakeet v3 folder or Retry with faster-whisper."
            )
        required_files = {
            "config.json",
            "vocab.txt",
            "encoder-model.int8.onnx",
            "decoder_joint-model.int8.onnx",
        }
        missing_files = sorted(
            filename
            for filename in required_files
            if not (model_root / filename).is_file()
        )
        if missing_files:
            raise TranscriptionError(
                "parakeet-onnx model directory is missing required files: "
                + ", ".join(missing_files)
            )

        cache_key = ("parakeet-onnx", selected_model, str(model_root), "int8")
        with self._model_cache_lock:
            parakeet_model = self._model_cache.get(cache_key)
            if parakeet_model is None:
                from onnx_asr import load_model

                parakeet_model = load_model(
                    selected_model,
                    path=str(model_root),
                    quantization="int8",
                    providers=["CPUExecutionProvider"],
                    preprocessor_config={
                        "use_numpy_preprocessors": True,
                        "max_concurrent_workers": 1,
                    },
                )
                self._model_cache[cache_key] = parakeet_model
        return parakeet_model, selected_model, route.requested_language

    @staticmethod
    def _parakeet_onnx_result(
        text: str, *, duration: float, model: str, requested_language: str
    ) -> Dict[str, Any]:
        """Build the common Parakeet ONNX transcription result."""
        is_v3 = model == PARAKEET_V3_MODEL
        return {
            "text": text,
            "segments": [
                {
                    "start": 0.0,
                    "end": duration,
                    "text": text,
                    "Time_Start": 0.0,
                    "Time_End": duration,
                    "Text": text,
                }
            ]
            if text
            else [],
            "language": None if is_v3 else "en",
            "requested_language": requested_language,
            "effective_language": "auto" if is_v3 else "en",
            "detected_language": None,
            "warnings": ["requested_language_not_enforced"] if is_v3 else [],
            "provider": "parakeet-onnx",
            "model": model,
        }

    def _transcribe_buffer_with_parakeet_onnx(
        self,
        audio_data: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
        model: str | None,
        language: str,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe raw 16-bit PCM directly from memory with Parakeet ONNX."""
        if not NUMPY_AVAILABLE or np is None:
            raise TranscriptionError(
                "Parakeet ONNX buffer transcription requires NumPy."
            )
        if sample_width != 2:
            raise TranscriptionError(
                "Parakeet ONNX microphone transcription requires 16-bit PCM audio."
            )
        if sample_rate <= 0 or channels <= 0:
            raise TranscriptionError("Invalid microphone audio format.")
        frame_bytes = sample_width * channels
        if not audio_data or len(audio_data) % frame_bytes:
            raise TranscriptionError("Invalid or incomplete microphone PCM buffer.")

        waveform = np.frombuffer(audio_data, dtype=np.int16)
        if channels > 1:
            waveform = waveform.reshape(-1, channels).mean(axis=1)
        waveform = waveform.astype(np.float32) / 32768.0
        parakeet_model, selected_model, requested_language = (
            self._load_parakeet_onnx_model(
                model=model,
                language=language,
                target_language=(
                    kwargs.get("target_lang")
                    if "target_lang" in kwargs
                    else kwargs.get("target_language")
                ),
                model_dir=kwargs.get("model_dir"),
            )
        )
        text = parakeet_model.recognize(
            waveform,
            sample_rate=sample_rate,
        ).strip()
        duration = (len(audio_data) // frame_bytes) / sample_rate
        return self._parakeet_onnx_result(
            text,
            duration=duration,
            model=selected_model,
            requested_language=requested_language,
        )

    def transcribe_buffer(
        self,
        audio_data: bytes,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Transcribe audio from an in-memory buffer without writing to disk when possible.

        Args:
            audio_data: Raw audio data as bytes
            sample_rate: Sample rate of the audio (e.g., 16000)
            channels: Number of channels (default: 1 for mono)
            sample_width: Sample width in bytes (default: 2 for 16-bit)
            provider: Transcription provider to use
            model: Model name to use
            language: Language code (e.g., 'en', 'es')
            **kwargs: Additional provider-specific parameters

        Returns:
            Dict with transcription results
        """
        # Select provider
        provider = provider or self.config["default_provider"]

        # Try direct buffer transcription for supported providers
        if provider == "faster-whisper" and FASTER_WHISPER_AVAILABLE:
            return self._transcribe_buffer_with_faster_whisper(
                audio_data,
                sample_rate,
                channels,
                sample_width,
                model,
                language,
                **kwargs,
            )
        # Retained until TASK-605; unreachable from production Parakeet facade.
        if provider == "parakeet-onnx":
            return self._transcribe_buffer_with_parakeet_onnx(
                audio_data,
                sample_rate,
                channels,
                sample_width,
                model,
                language or "en",
                **kwargs,
            )
        # Skip qwen2audio for now - it loads a large model
        # elif provider == 'qwen2audio' and QWEN2AUDIO_AVAILABLE:
        #     return self._transcribe_buffer_with_qwen2audio(
        #         audio_data, sample_rate, channels, sample_width,
        #         language, **kwargs
        #     )
        elif provider == "parakeet-mlx" and PARAKEET_MLX_AVAILABLE:
            return self._transcribe_buffer_with_parakeet_mlx(
                audio_data,
                sample_rate,
                channels,
                sample_width,
                model,
                language,
                **kwargs,
            )

        # Fallback to file-based transcription for other providers
        logger.debug(
            f"Provider {provider} requires file-based transcription, using temporary file"
        )

        # Create an in-memory WAV file
        wav_buffer = io.BytesIO()

        try:
            # Write WAV header and data
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(channels)
                wav_file.setsampwidth(sample_width)
                wav_file.setframerate(sample_rate)
                wav_file.writeframes(audio_data)

            # Reset buffer position to beginning
            wav_buffer.seek(0)

            # Create a temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                tmp_file.write(wav_buffer.getvalue())
                tmp_file.flush()
                tmp_path = tmp_file.name

            # Use the regular transcribe method with the temp file
            result = self.transcribe(
                audio_path=tmp_path,
                provider=provider,
                model=model,
                language=language,
                **kwargs,
            )

            return result

        finally:
            # Clean up the temporary file
            if "tmp_path" in locals() and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception as e:
                    logger.warning(f"Failed to clean up temporary file {tmp_path}: {e}")

            # Close the buffer
            wav_buffer.close()

    def _ensure_wav_format(self, audio_path: str) -> str:
        """
        Convert audio to WAV format if needed.

        Returns:
            Path to WAV file (may be same as input if already WAV)
        """
        audio_path = Path(audio_path)
        logger.debug(
            f"Checking audio format for: {audio_path}, suffix: {audio_path.suffix}"
        )

        # Check if already WAV
        if audio_path.suffix.lower() == ".wav":
            logger.debug(f"Audio is already in WAV format: {audio_path}")
            return str(audio_path)

        # Convert to WAV
        wav_path = audio_path.with_suffix(".wav")

        # If file exists with same name, use temp file
        if wav_path.exists():
            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            wav_path = Path(temp_file.name)
            temp_file.close()

        try:
            logger.info(f"Converting audio to WAV: {audio_path} -> {wav_path}")
            self._convert_to_wav(str(audio_path), str(wav_path))
            logger.info(f"Successfully converted to WAV: {wav_path}")
            return str(wav_path)
        except Exception as e:
            # Clean up on error
            if wav_path.exists() and wav_path != audio_path:
                wav_path.unlink()
                logger.debug(f"Cleaned up failed conversion output: {wav_path}")
            raise ConversionError(f"Failed to convert to WAV: {str(e)}") from e

    def _convert_to_wav(self, input_path: str, output_path: str):
        """Convert audio file to WAV using ffmpeg."""

        # Find ffmpeg
        ffmpeg_cmd = self._find_ffmpeg()

        # Conversion parameters optimized for speech recognition
        # 16kHz mono is standard for most speech models
        command = [
            ffmpeg_cmd,
            "-i",
            input_path,
            "-ar",
            "16000",  # 16kHz sample rate
            "-ac",
            "1",  # Mono
            "-c:a",
            "pcm_s16le",  # 16-bit PCM
            "-y",  # Overwrite output
            output_path,
        ]

        logger.debug(f"Running FFmpeg command: {' '.join(command)}")

        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            logger.info(f"FFmpeg conversion successful: {output_path}")
            logger.debug(f"FFmpeg stdout: {result.stdout}")
            if result.stderr:
                logger.debug(f"FFmpeg stderr: {result.stderr}")

        except subprocess.CalledProcessError as e:
            raise ConversionError(f"FFmpeg conversion failed: {e.stderr}") from e

    def _find_ffmpeg(self) -> str:
        """Find ffmpeg executable."""
        # Check config first
        ffmpeg_path = get_cli_setting("media_processing.ffmpeg_path")
        if ffmpeg_path and os.path.exists(ffmpeg_path):
            return ffmpeg_path

        # Check common locations
        import shutil

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            return ffmpeg

        # Platform-specific paths
        if os.name == "nt":  # Windows
            common_paths = [
                "C:\\Program Files\\ffmpeg\\bin\\ffmpeg.exe",
                "C:\\ffmpeg\\bin\\ffmpeg.exe",
            ]
            for path in common_paths:
                if os.path.exists(path):
                    return path

        raise FileNotFoundError(
            "ffmpeg not found. Please install ffmpeg or set media_processing.ffmpeg_path in config"
        )

    def _transcribe_with_faster_whisper(
        self,
        audio_path: str,
        model: str,
        language: str,
        vad_filter: bool,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe using faster-whisper."""

        if target_lang is not None:
            if not isinstance(target_lang, str):
                raise TranscriptionError(
                    "faster-whisper translation target must be target en."
                )
            normalized_target = target_lang.strip().lower()
            if normalized_target and normalized_target != "en":
                raise TranscriptionError(
                    "faster-whisper translation only supports target en."
                )
            target_lang = normalized_target or None

        if not FASTER_WHISPER_AVAILABLE:
            logger.error("faster-whisper is not installed")
            raise TranscriptionError("faster-whisper is not installed")

        # Use default model if not specified
        if not model:
            model = self.config.get("default_model", "base")
            logger.info(f"No model specified, using default: {model}")

        logger.info(
            f"Starting faster-whisper transcription: model={model}, language={language}, source_lang={source_lang}, target_lang={target_lang}"
        )
        audio_exists = os.path.exists(audio_path)
        try:
            audio_size = os.path.getsize(audio_path) if audio_exists else "N/A"
        except OSError as e:
            logger.debug(f"Could not read audio file size for {audio_path}: {e}")
            audio_size = "N/A"
        logger.info(
            f"Audio file path: {audio_path}, exists: {audio_exists}, size: {audio_size} bytes"
        )
        logger.debug(f"VAD filter: {vad_filter}, additional kwargs: {kwargs}")

        # Verify audio file exists and is readable
        if not audio_exists:
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        if progress_callback:
            try:
                progress_callback(
                    0,
                    f"Starting transcription with {model}...",
                    {"stage": "starting", "model": model, "provider": "faster-whisper"},
                )
            except Exception as e:
                _handle_progress_callback_error(e)

        # Get or create model instance with thread safety. Routed batch calls
        # can narrow execution to local INT8 without changing direct callers'
        # configured compute type or existing download behavior.
        effective_compute_type = (
            kwargs.get("compute_type") or self.config["compute_type"]
        )
        effective_local_files_only = bool(kwargs.get("local_files_only", False))
        cache_key = (
            model,
            self.config["device"],
            effective_compute_type,
            effective_local_files_only,
        )

        with self._model_cache_lock:
            if cache_key not in self._model_cache:
                logger.info(
                    f"Loading Whisper model: {model} "
                    f"(device: {self.config['device']}, "
                    f"compute_type: {effective_compute_type}, "
                    f"local_files_only: {effective_local_files_only})"
                )

                # Report model loading progress
                if progress_callback:
                    try:
                        # Check if this is likely a first-time download
                        is_huggingface_model = "/" in model
                        if is_huggingface_model and not effective_local_files_only:
                            progress_callback(
                                0,
                                f"Downloading model '{model}' from HuggingFace (this may take several minutes on first use)...",
                                {
                                    "stage": "model_downloading",
                                    "model": model,
                                    "provider": "faster-whisper",
                                },
                            )
                        else:
                            progress_callback(
                                0,
                                f"Loading Whisper model: {model} (this may take a few minutes on first use)...",
                                {
                                    "stage": "model_loading",
                                    "model": model,
                                    "provider": "faster-whisper",
                                },
                            )
                    except Exception as e:
                        logger.warning(
                            f"Progress callback error during model loading: {e}"
                        )

                model_load_start = time.time()
                try:
                    # Use protect_file_descriptors to handle the file descriptor issue
                    with protect_file_descriptors():
                        self._model_cache[cache_key] = WhisperModel(
                            model,
                            device=self.config["device"],
                            compute_type=effective_compute_type,
                            download_root=None,  # Use default cache directory
                            local_files_only=effective_local_files_only,
                        )
                    model_load_time = time.time() - model_load_start
                    logger.info(
                        f"Whisper model loaded successfully in {model_load_time:.2f} seconds"
                    )

                    # Report model loaded
                    if progress_callback:
                        try:
                            progress_callback(
                                2,
                                f"Model loaded successfully in {model_load_time:.1f}s",
                                {
                                    "stage": "model_loaded",
                                    "load_time": model_load_time,
                                    "model": model,
                                    "provider": "faster-whisper",
                                },
                            )
                        except Exception as e:
                            logger.warning(
                                f"Progress callback error after model loading: {e}"
                            )
                except Exception as e:
                    logger.opt(exception=True).error(
                        f"Failed to load Whisper model: {str(e)}"
                    )
                    # Provide more helpful error message
                    error_msg = f"Failed to load model {model}: {str(e)}"

                    # Check for invalid model size error
                    if "Invalid model size" in str(e):
                        error_msg = f"The model '{model}' is not recognized by faster-whisper.\n\n"
                        error_msg += "This usually happens when:\n"
                        error_msg += "1. The model name is misspelled\n"
                        error_msg += (
                            "2. A display name was used instead of the model ID\n"
                        )
                        error_msg += "3. The model requires special handling\n\n"
                        error_msg += "Try using one of these standard models instead:\n"
                        error_msg += (
                            "• tiny, base, small, medium, large, large-v2, large-v3\n"
                        )
                        error_msg += (
                            "• Or distil models: distil-large-v2, distil-large-v3\n"
                        )

                        # If it's a HuggingFace model path, provide specific guidance
                        if "/" in model:
                            error_msg += f"\n\nNote: '{model}' appears to be a HuggingFace model path."
                            error_msg += "\nThis model may need to be downloaded first or may not be compatible with faster-whisper."

                            # Report failure to callback
                            if progress_callback:
                                try:
                                    progress_callback(
                                        0,
                                        f"Model '{model}' not compatible with faster-whisper",
                                        {
                                            "stage": "model_error",
                                            "error": "incompatible_model",
                                            "model": model,
                                        },
                                    )
                                except Exception:
                                    pass

                    elif "bad value(s) in fds_to_keep" in str(e):
                        error_msg += "\n\nThis error typically occurs when file descriptors are not properly handled."
                        error_msg += "\nPossible solutions:"
                        error_msg += "\n1. Restart the application"
                        error_msg += "\n2. Pre-download the model manually:"
                        error_msg += (
                            f"\n   huggingface-cli download openai/whisper-{model}"
                        )
                        error_msg += "\n3. Set environment variable before starting:"
                        error_msg += (
                            "\n   export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES"
                        )

                    raise TranscriptionError(error_msg) from e

            whisper_model = self._model_cache[cache_key]
        logger.debug(f"Using cached Whisper model for {cache_key}")

        # Use source_lang if provided, otherwise fall back to language
        transcribe_language = source_lang or language

        # faster-whisper can translate to English while auto-detecting the source.
        task = (
            "translate"
            if target_lang == "en" and transcribe_language != "en"
            else "transcribe"
        )

        logger.info(f"Transcription task: {task}, language: {transcribe_language}")

        # Transcription options
        options = {
            "beam_size": 5,
            "best_of": 5,
            "vad_filter": vad_filter,
            "language": transcribe_language if transcribe_language != "auto" else None,
            "task": task,
        }

        try:
            # Perform transcription
            if progress_callback:
                try:
                    device_info = (
                        f" on {self.config['device'].upper()}"
                        if self.config["device"] != "cpu"
                        else " on CPU (this may take several minutes)"
                    )
                    progress_callback(
                        3,
                        f"Starting transcription with {model}{device_info}...",
                        {
                            "device": self.config["device"],
                            "compute_type": effective_compute_type,
                            "model": model,
                            "provider": "faster-whisper",
                        },
                    )
                except Exception as e:
                    _handle_progress_callback_error(e)

            logger.info(f"Starting Whisper transcription with options: {options}")
            transcribe_start = time.time()

            try:
                logger.info(f"Calling whisper_model.transcribe() on file: {audio_path}")
                segments_generator, info = whisper_model.transcribe(
                    audio_path, **options
                )
                logger.info(
                    "whisper_model.transcribe() returned successfully, got generator and info"
                )
            except Exception as e:
                logger.opt(exception=True).error(
                    f"whisper_model.transcribe() failed: {type(e).__name__}: {str(e)}"
                )
                raise TranscriptionError(
                    f"Whisper transcription failed: {str(e)}"
                ) from e

            logger.debug("Whisper transcription started, processing segments...")

            # Get total duration for progress calculation
            total_duration = info.duration if info.duration else 0
            logger.info(f"Audio duration: {total_duration:.2f} seconds")

            # Log detection info
            if info.language:
                logger.info(
                    f"Detected language: {info.language} "
                    f"(confidence: {info.language_probability:.2f})"
                )
                if progress_callback:
                    try:
                        progress_callback(
                            5,
                            f"Language detected: {info.language} (confidence: {info.language_probability:.2f})",
                            {
                                "language": info.language,
                                "confidence": info.language_probability,
                            },
                        )
                    except Exception as e:
                        _handle_progress_callback_error(e)

            # Collect segments
            segments = []
            full_text = []
            segment_count = 0
            last_progress = 5  # Start after language detection
            segment_start_time = time.time()
            last_update_time = time.time()

            # Wrap segment processing in try-except to handle cancellation
            try:
                for segment in segments_generator:
                    segment_dict = {
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text.strip(),
                        "Time_Start": segment.start,  # Legacy format support
                        "Time_End": segment.end,
                        "Text": segment.text.strip(),
                    }
                    segments.append(segment_dict)
                    # Only add non-empty text to full_text to avoid extra spaces when joining
                    stripped_text = segment.text.strip()
                    if stripped_text:
                        full_text.append(stripped_text)
                    segment_count += 1

                    if segment_count % 10 == 0:
                        logger.debug(
                            f"Processed {segment_count} segments, last segment: {segment.start:.1f}s - {segment.end:.1f}s"
                        )

                    # Calculate and report progress
                    if progress_callback and total_duration > 0:
                        # Calculate progress based on time (5-95% range, leaving room for finalization)
                        time_progress = 5 + (segment.end / total_duration) * 90
                        current_time = time.time()

                        # Update if progress increased by at least 1% OR if 5 seconds have passed since last update
                        if (
                            time_progress - last_progress >= 1
                            or (current_time - last_update_time) >= 5
                        ):
                            try:
                                # Add processing speed info
                                elapsed = current_time - transcribe_start
                                speed = segment.end / elapsed if elapsed > 0 else 0
                                speed_text = (
                                    f" ({speed:.1f}x speed)" if speed > 0 else ""
                                )

                                progress_callback(
                                    time_progress,
                                    f"Transcribing with {model}: {segment.end:.1f}s / {total_duration:.1f}s{speed_text}",
                                    {
                                        "segment_num": segment_count,
                                        "segment_text": segment.text.strip(),
                                        "current_time": segment.end,
                                        "total_time": total_duration,
                                        "processing_speed": speed,
                                        "model": model,
                                        "provider": "faster-whisper",
                                    },
                                )
                                last_update_time = current_time
                            except Exception as e:
                                # Re-raise cancellation errors, ignore others
                                from ..Local_Ingestion.audio_processing import (
                                    AudioTranscriptionError,
                                )

                                if (
                                    isinstance(e, AudioTranscriptionError)
                                    or "cancelled by user" in str(e).lower()
                                ):
                                    raise  # Re-raise cancellation to outer handler
                                _handle_progress_callback_error(e)
                            last_progress = time_progress

            except Exception as e:
                # Check if this is a cancellation - check both the exception type and message
                from ..Local_Ingestion.audio_processing import AudioTranscriptionError

                if (
                    isinstance(e, AudioTranscriptionError)
                    or "cancelled by user" in str(e).lower()
                ):
                    logger.warning(
                        f"Transcription cancelled by user: {type(e).__name__}: {e}"
                    )
                    # Create a partial result with what we have so far
                    result = {
                        "text": " ".join(full_text) + " [CANCELLED]",
                        "segments": segments,
                        "language": info.language if "info" in locals() else None,
                        "language_probability": info.language_probability
                        if "info" in locals()
                        else None,
                        "duration": segment.end if "segment" in locals() else 0,
                        "provider": "faster-whisper",
                        "model": model,
                        "status": "cancelled",
                    }
                    return result
                else:
                    # Re-raise other exceptions
                    raise

            segment_time = time.time() - segment_start_time
            total_time = time.time() - transcribe_start

            result = {
                "text": " ".join(full_text),
                "segments": segments,
                "language": info.language,
                "language_probability": info.language_probability,
                "duration": info.duration,
                "provider": "faster-whisper",
                "model": model,
            }

            logger.info("Faster-whisper transcription complete:")
            logger.info(f"  - Total segments: {len(segments)}")
            logger.info(f"  - Total characters: {len(result['text'])}")
            logger.info(
                f"  - Processing time: {total_time:.2f}s (segment collection: {segment_time:.2f}s)"
            )
            logger.info(
                f"  - Speed: {total_duration / total_time:.2f}x realtime"
                if total_duration > 0
                else "  - Speed: N/A"
            )

            # Add translation info if applicable
            if task == "translate":
                result["task"] = "translation"
                result["source_language"] = (
                    info.language
                    if transcribe_language in (None, "auto")
                    else transcribe_language
                )
                result["target_language"] = "en"
                result["translation"] = result["text"]

            # Final progress update
            if progress_callback:
                try:
                    progress_callback(
                        100,
                        f"Transcription complete: {len(segments)} segments, {len(result['text'])} characters",
                        {
                            "total_segments": len(segments),
                            "total_chars": len(result["text"]),
                            "duration": info.duration,
                        },
                    )
                except Exception as e:
                    _handle_progress_callback_error(e)

            return result

        except Exception as e:
            logger.opt(exception=True).error(
                f"Faster-whisper transcription failed: {str(e)}"
            )
            raise TranscriptionError(f"Transcription failed: {str(e)}") from e

    def _transcribe_with_qwen2audio(
        self,
        audio_path: str,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe using Qwen2Audio model."""

        if not QWEN2AUDIO_AVAILABLE:
            logger.error("Qwen2Audio dependencies not installed")
            raise TranscriptionError(
                "Qwen2Audio dependencies not installed. "
                "Install with: pip install transformers torch"
            )
        _ensure_qwen2audio_imports()

        logger.info("Starting Qwen2Audio transcription")
        transcribe_start = time.time()

        # Report progress
        if progress_callback:
            try:
                progress_callback(
                    0,
                    "Starting transcription with Qwen2Audio 7B Instruct...",
                    {
                        "stage": "transcription_start",
                        "model": "Qwen/Qwen2-Audio-7B-Instruct",
                        "provider": "qwen2audio",
                    },
                )
            except Exception as e:
                _handle_progress_callback_error(e)

        if not SOUNDFILE_AVAILABLE:
            raise TranscriptionError("soundfile required for Qwen2Audio")

        # Lazy load Qwen2Audio models
        if self._qwen_processor is None:
            logger.info("Loading Qwen2Audio model for first time...")
            model_load_start = time.time()
            try:
                self._qwen_processor = AutoProcessor.from_pretrained(
                    "Qwen/Qwen2-Audio-7B-Instruct"
                )
                self._qwen_model = Qwen2AudioForConditionalGeneration.from_pretrained(
                    "Qwen/Qwen2-Audio-7B-Instruct",
                    torch_dtype=torch.float16
                    if torch.cuda.is_available()
                    else torch.float32,
                    device_map="auto",
                )
                model_load_time = time.time() - model_load_start
                logger.info(
                    f"Qwen2Audio model loaded successfully in {model_load_time:.2f} seconds"
                )
            except Exception as e:
                logger.opt(exception=True).error(
                    f"Failed to load Qwen2Audio model: {str(e)}"
                )
                raise TranscriptionError(f"Failed to load Qwen2Audio: {str(e)}") from e

        try:
            # Load audio
            logger.debug(f"Loading audio file: {audio_path}")
            audio_data, sample_rate = sf.read(audio_path)
            logger.info(
                f"Loaded audio: sample_rate={sample_rate}, duration={len(audio_data) / sample_rate:.2f}s"
            )

            # Prepare prompt for transcription
            prompt_text = (
                "System: You are a transcription model.\n"
                "User: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
                "Assistant:"
            )

            # Process audio
            logger.debug("Processing audio with Qwen2Audio processor")
            process_start = time.time()

            inputs = self._qwen_processor(
                text=prompt_text,
                audios=audio_data,
                return_tensors="pt",
                sampling_rate=sample_rate,
            )

            process_time = time.time() - process_start
            logger.debug(f"Audio processing completed in {process_time:.2f} seconds")

            # Move to device
            device = self._qwen_model.device
            for k, v in inputs.items():
                if isinstance(v, torch.Tensor):
                    inputs[k] = v.to(device)

            # Generate transcription
            logger.info("Generating transcription with Qwen2Audio")
            generate_start = time.time()

            with torch.no_grad():
                generated_ids = self._qwen_model.generate(**inputs, max_new_tokens=512)

            generate_time = time.time() - generate_start
            logger.info(f"Generation completed in {generate_time:.2f} seconds")

            # Decode output
            transcription = self._qwen_processor.decode(
                generated_ids[0], skip_special_tokens=True
            )

            # Extract transcription after "Assistant:"
            if "Assistant:" in transcription:
                transcription = transcription.split("Assistant:")[-1].strip()

            # Create segment (Qwen2Audio doesn't provide timestamps)
            total_time = time.time() - transcribe_start

            logger.info("Qwen2Audio transcription complete:")
            logger.info(f"  - Total characters: {len(transcription)}")
            logger.info(f"  - Total time: {total_time:.2f}s")
            logger.debug(f"First 200 chars: {transcription[:200]}...")

            return {
                "text": transcription,
                "segments": [
                    {
                        "start": 0.0,
                        "end": 0.0,  # Duration unknown without processing
                        "text": transcription,
                        "Time_Start": 0.0,
                        "Time_End": 0.0,
                        "Text": transcription,
                    }
                ],
                "language": "unknown",  # Qwen2Audio doesn't detect language
            }

        except Exception as e:
            logger.opt(exception=True).error(
                f"Qwen2Audio transcription failed: {str(e)}"
            )
            raise TranscriptionError(
                f"Qwen2Audio transcription failed: {str(e)}"
            ) from e

    def _transcribe_with_parakeet(
        self,
        audio_path: str,
        model: Optional[str] = None,
        language: Optional[str] = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe using NVIDIA Parakeet models via NeMo."""

        if not NEMO_AVAILABLE:
            logger.error("NeMo toolkit not installed")
            raise TranscriptionError(
                "NeMo toolkit not installed. "
                "Install with: pip install nemo-toolkit[asr]"
            )
        _ensure_torch_import()

        model = model or "nvidia/parakeet-tdt-1.1b"
        logger.info(f"Starting Parakeet transcription with model: {model}")
        transcribe_start = time.time()

        # Report progress
        if progress_callback:
            try:
                progress_callback(
                    0,
                    f"Starting transcription with Parakeet model: {model}...",
                    {
                        "stage": "transcription_start",
                        "model": model,
                        "provider": "parakeet",
                    },
                )
            except Exception as e:
                _handle_progress_callback_error(e)

        # Lazy load Parakeet model
        if self._parakeet_model is None:
            model_name = model or "nvidia/parakeet-tdt-1.1b"
            logger.info(f"Loading Parakeet model: {model_name} for first time...")
            model_load_start = time.time()
            try:
                model_name = model or "nvidia/parakeet-tdt-1.1b"
                self._parakeet_model = nemo_asr.models.ASRModel.from_pretrained(
                    model_name=model_name
                )

                # Enable optimizations for streaming/long audio
                self._parakeet_model.change_attention_model(
                    "rel_pos_local_attn", context_sizes=[128, 128]
                )
                self._parakeet_model.change_subsampling_conv_chunking_factor(1)

                # Move to appropriate device
                if self.config["device"] == "cuda" and torch.cuda.is_available():
                    self._parakeet_model = self._parakeet_model.cuda()

                model_load_time = time.time() - model_load_start
                logger.info(
                    f"Parakeet model loaded successfully in {model_load_time:.2f} seconds"
                )
                logger.debug(f"Model device: {self._parakeet_model.device}")

            except Exception as e:
                logger.opt(exception=True).error(
                    f"Failed to load Parakeet model: {str(e)}"
                )
                raise TranscriptionError(
                    f"Failed to load Parakeet model: {str(e)}"
                ) from e

        try:
            # Transcribe the audio
            logger.info(f"Transcribing audio file: {audio_path}")
            transcribe_audio_start = time.time()

            transcripts = self._parakeet_model.transcribe(
                paths2audio_files=[audio_path],
                batch_size=1,
                return_hypotheses=True,
                verbose=False,
            )

            transcribe_audio_time = time.time() - transcribe_audio_start
            logger.info(
                f"Parakeet transcription completed in {transcribe_audio_time:.2f} seconds"
            )

            # Process results
            if transcripts and len(transcripts) > 0:
                # Get the first (and only) transcript
                transcript = transcripts[0]

                # Handle different return formats from NeMo
                if isinstance(transcript, str):
                    text = transcript
                elif hasattr(transcript, "text"):
                    text = transcript.text
                elif isinstance(transcript, list) and len(transcript) > 0:
                    text = transcript[0]
                else:
                    text = str(transcript)

                # Create segments (Parakeet doesn't provide timestamps by default)
                total_time = time.time() - transcribe_start

                logger.info("Parakeet transcription complete:")
                logger.info(f"  - Total characters: {len(text)}")
                logger.info(f"  - Total time: {total_time:.2f}s")
                logger.debug(f"First 200 chars: {text[:200]}...")

                return {
                    "text": text,
                    "segments": [
                        {
                            "start": 0.0,
                            "end": 0.0,
                            "text": text,
                            "Time_Start": 0.0,
                            "Time_End": 0.0,
                            "Text": text,
                        }
                    ],
                    "language": language or "unknown",
                    "provider": "parakeet",
                    "model": model or "nvidia/parakeet-tdt-1.1b",
                }
            else:
                logger.error("Parakeet produced no transcription output")
                raise TranscriptionError("No transcription produced")

        except Exception as e:
            logger.opt(exception=True).error(f"Parakeet transcription failed: {str(e)}")
            raise TranscriptionError(f"Parakeet transcription failed: {str(e)}") from e

    def _transcribe_with_canary(
        self,
        audio_path: str,
        model: Optional[str] = None,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        chunk_len_in_secs: Optional[float] = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe using NVIDIA Canary model with chunked inference for long audio."""

        # Use configured chunk length if not specified
        chunk_len_in_secs = chunk_len_in_secs or self.config["chunk_length_seconds"]

        model = model or "nvidia/canary-1b-flash"
        logger.info(f"Starting Canary transcription with model: {model}")
        logger.info(
            f"Source language: {source_lang}, Target language: {target_lang}, Chunk length: {chunk_len_in_secs}s"
        )
        transcribe_start = time.time()

        # Report progress
        if progress_callback:
            try:
                progress_callback(
                    0,
                    f"Starting transcription with Canary model: {model}...",
                    {
                        "stage": "transcription_start",
                        "model": model,
                        "provider": "canary",
                    },
                )
            except Exception as e:
                _handle_progress_callback_error(e)

        if not NEMO_AVAILABLE:
            logger.error("NeMo toolkit not installed")
            raise TranscriptionError(
                "NeMo toolkit not installed. "
                "Install with: pip install nemo-toolkit[asr]"
            )
        _ensure_torch_import()

        # Import additional NeMo modules needed for Canary
        try:
            from nemo.collections.asr.models import EncDecMultiTaskModel
            from nemo.collections.asr.parts.utils.transcribe_utils import (
                transcribe_partial_audio,  # noqa: F401
                get_buffered_pred_feat_multitaskAED,
            )
        except ImportError as e:
            raise TranscriptionError(
                f"Failed to import required NeMo modules: {str(e)}"
            ) from e

        # Lazy load Canary model
        if self._canary_model is None:
            model_name = model or "nvidia/canary-1b-flash"
            logger.info(f"Loading Canary model: {model_name} for first time...")
            model_load_start = time.time()
            try:
                model_name = model or "nvidia/canary-1b-flash"
                self._canary_model = EncDecMultiTaskModel.from_pretrained(
                    model_name=model_name
                )

                # Initialize decoding strategy
                self._canary_decoding = self._canary_model.decoding

                # Move to appropriate device
                if self.config["device"] == "cuda" and torch.cuda.is_available():
                    self._canary_model = self._canary_model.cuda()

                # Set to evaluation mode
                self._canary_model.eval()

                model_load_time = time.time() - model_load_start
                logger.info(
                    f"Canary model loaded successfully in {model_load_time:.2f} seconds"
                )
                logger.debug(f"Model device: {self._canary_model.device}")

            except Exception as e:
                logger.opt(exception=True).error(
                    f"Failed to load Canary model: {str(e)}"
                )
                raise TranscriptionError(
                    f"Failed to load Canary model: {str(e)}"
                ) from e

        try:
            # Determine task type based on target language
            taskname = (
                "s2t_translation"
                if target_lang and target_lang != source_lang
                else "asr"
            )
            logger.info(f"Canary task type: {taskname}")

            # Map language codes to Canary format
            lang_map = {
                "en": "en",
                "de": "de",
                "es": "es",
                "fr": "fr",
                "english": "en",
                "german": "de",
                "spanish": "es",
                "french": "fr",
            }

            source_lang = lang_map.get((source_lang or "en").lower(), "en")
            if target_lang:
                target_lang = lang_map.get(target_lang.lower(), target_lang)

            # For ASR, source and target should be the same
            if taskname == "asr":
                target_lang = source_lang

            # Create manifest entry for Canary
            manifest_entry = {
                "audio_filepath": audio_path,
                "taskname": taskname,
                "source_lang": source_lang,
                "target_lang": target_lang or source_lang,
                "pnc": "yes",  # Punctuation and capitalization
                "answer": "na",  # Not used for inference
                "duration": None,  # Will be computed
            }

            # Get audio duration
            logger.debug(f"Getting audio info for: {audio_path}")
            audio_info = sf.info(audio_path)
            duration = audio_info.duration
            manifest_entry["duration"] = duration
            logger.info(f"Audio duration: {duration:.2f} seconds")

            # Use chunked inference for long audio
            if duration > chunk_len_in_secs:
                logger.info(
                    f"Using chunked inference for {duration:.1f}s audio (chunk size: {chunk_len_in_secs}s)"
                )
                chunk_start = time.time()

                # Prepare for chunked processing
                model_stride_in_secs = 0.04  # 40ms model stride
                tokens_per_chunk = int(chunk_len_in_secs / model_stride_in_secs)

                # Perform chunked transcription
                hyps = get_buffered_pred_feat_multitaskAED(
                    self._canary_model.cfg.preprocessor,
                    [manifest_entry],
                    self._canary_model,
                    chunk_len_in_secs,
                    tokens_per_chunk,
                    self._canary_model.device,
                )

                # Extract transcription text
                text = hyps[0] if hyps else ""

                chunk_time = time.time() - chunk_start
                logger.info(
                    f"Chunked transcription completed in {chunk_time:.2f} seconds"
                )
                logger.debug(
                    f"Number of chunks processed: {int(duration / chunk_len_in_secs) + 1}"
                )

            else:
                # For short audio, use regular inference
                logger.info(f"Using regular inference for {duration:.1f}s audio")
                regular_start = time.time()

                transcripts = self._canary_model.transcribe(
                    audio=[audio_path],
                    batch_size=1,
                    task=taskname,
                    source_lang=source_lang,
                    target_lang=target_lang,
                    pnc=True,
                    verbose=False,
                )

                text = transcripts[0] if transcripts else ""

                regular_time = time.time() - regular_start
                logger.info(
                    f"Regular transcription completed in {regular_time:.2f} seconds"
                )

            # Create response
            total_time = time.time() - transcribe_start

            logger.info("Canary transcription complete:")
            logger.info(f"  - Task: {taskname}")
            logger.info(f"  - Total characters: {len(text)}")
            logger.info(f"  - Total time: {total_time:.2f}s")
            logger.info(
                f"  - Speed: {duration / total_time:.2f}x realtime"
                if duration > 0
                else "  - Speed: N/A"
            )
            logger.debug(f"First 200 chars: {text[:200]}...")

            result = {
                "text": text,
                "segments": [
                    {
                        "start": 0.0,
                        "end": duration,
                        "text": text,
                        "Time_Start": 0.0,
                        "Time_End": duration,
                        "Text": text,
                    }
                ],
                "language": source_lang,
                "provider": "canary",
                "model": model or "nvidia/canary-1b-flash",
                "task": taskname,
            }

            # Add translation info if applicable
            if taskname == "s2t_translation":
                result["source_language"] = source_lang
                result["target_language"] = target_lang
                result["translation"] = text

            return result

        except Exception as e:
            logger.opt(exception=True).error(f"Canary transcription failed: {str(e)}")
            raise TranscriptionError(f"Canary transcription failed: {str(e)}") from e

    def _transcribe_with_lightning_whisper_mlx(
        self,
        audio_path: str,
        model: Optional[str] = None,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        batch_size: Optional[int] = None,
        quant: Optional[str] = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe using Lightning Whisper MLX (Apple Silicon optimized)."""

        if not LIGHTNING_WHISPER_AVAILABLE:
            logger.error("lightning-whisper-mlx is not installed")
            raise TranscriptionError("lightning-whisper-mlx is not installed")

        # Use configured settings or provided parameters
        batch_size = batch_size or self._lightning_whisper_config["batch_size"]
        quant = quant or self._lightning_whisper_config["quant"]

        # Map model names to lightning-whisper-mlx format
        model = model or self.config["default_model"]

        # Lightning Whisper MLX supports same model names as Whisper
        # but may need mapping for some variants
        model_mapping = {
            "large": "large-v3",
            "distil-large-v2": "distil-large-v2",
            "distil-large-v3": "distil-large-v3",
            "distil-medium.en": "distil-medium.en",
            "distil-small.en": "distil-small.en",
        }

        model = model_mapping.get(model, model)

        logger.info(
            f"Starting Lightning Whisper MLX transcription: model={model}, batch_size={batch_size}, quant={quant}"
        )
        logger.info(f"Source language: {source_lang}, Target language: {target_lang}")
        transcribe_start = time.time()

        # Lazy load Lightning Whisper MLX model with thread safety.
        lightning_model = self._lightning_whisper_model
        if (
            lightning_model is None
            or getattr(lightning_model, "_model_name", None) != model
            or getattr(lightning_model, "_batch_size", None) != batch_size
            or getattr(lightning_model, "_quant", None) != quant
        ):
            with self._lightning_whisper_model_lock:
                lightning_model = self._lightning_whisper_model
                if (
                    lightning_model is None
                    or getattr(lightning_model, "_model_name", None) != model
                    or getattr(lightning_model, "_batch_size", None) != batch_size
                    or getattr(lightning_model, "_quant", None) != quant
                ):
                    logger.info(f"Loading Lightning Whisper MLX model: {model}")
                    model_load_start = time.time()

                    try:
                        lightning_whisper_cls = _ensure_lightning_whisper_mlx_import()
                        lightning_model = lightning_whisper_cls(
                            model=model, batch_size=batch_size, quant=quant
                        )
                        # Store config for cache comparison
                        lightning_model._model_name = model
                        lightning_model._batch_size = batch_size
                        lightning_model._quant = quant
                        self._lightning_whisper_model = lightning_model

                        model_load_time = time.time() - model_load_start
                        logger.info(
                            f"Lightning Whisper MLX model loaded successfully in {model_load_time:.2f} seconds"
                        )

                    except Exception as e:
                        logger.opt(exception=True).error(
                            f"Failed to load Lightning Whisper MLX model: {str(e)}"
                        )
                        raise TranscriptionError(
                            f"Failed to load Lightning Whisper MLX model: {str(e)}"
                        ) from e

        try:
            # Report progress
            if progress_callback:
                try:
                    progress_callback(
                        0,
                        f"Starting transcription with Lightning Whisper MLX model: {model}...",
                        {
                            "stage": "transcription_start",
                            "model": model,
                            "provider": "lightning-whisper-mlx",
                        },
                    )
                except Exception as e:
                    _handle_progress_callback_error(e)

            logger.info(f"Transcribing audio file: {audio_path}")
            transcribe_audio_start = time.time()

            # Transcribe the audio
            # Lightning Whisper MLX returns a dict with 'text' and possibly other fields
            result_dict = lightning_model.transcribe(audio_path)

            transcribe_audio_time = time.time() - transcribe_audio_start
            logger.info(
                f"Lightning Whisper MLX transcription completed in {transcribe_audio_time:.2f} seconds"
            )

            # Handle different return formats from Lightning Whisper MLX
            if isinstance(result_dict, dict):
                # Expected format
                text = result_dict.get("text", "")
                segments = result_dict.get("segments", [])
            elif isinstance(result_dict, list):
                # Some versions return a list
                logger.warning(
                    "Lightning Whisper MLX returned a list instead of dict, converting..."
                )
                text = " ".join(str(item) for item in result_dict if item)
                segments = []
            else:
                # Fallback
                logger.warning(
                    f"Unexpected result type from Lightning Whisper MLX: {type(result_dict)}"
                )
                text = str(result_dict)
                segments = []

            # If no segments provided, create a single segment
            if not segments and text:
                segments = [
                    {
                        "start": 0.0,
                        "end": 0.0,  # Duration unknown
                        "text": text,
                        "Time_Start": 0.0,
                        "Time_End": 0.0,
                        "Text": text,
                    }
                ]
            else:
                # Ensure segments have the expected format
                formatted_segments = []
                for seg in segments:
                    if isinstance(seg, dict):
                        formatted_segments.append(
                            {
                                "start": seg.get("start", 0.0),
                                "end": seg.get("end", 0.0),
                                "text": seg.get("text", "").strip(),
                                "Time_Start": seg.get("start", 0.0),
                                "Time_End": seg.get("end", 0.0),
                                "Text": seg.get("text", "").strip(),
                            }
                        )
                    else:
                        # Handle non-dict segments (e.g., strings)
                        formatted_segments.append(
                            {
                                "start": 0.0,
                                "end": 0.0,
                                "text": str(seg).strip(),
                                "Time_Start": 0.0,
                                "Time_End": 0.0,
                                "Text": str(seg).strip(),
                            }
                        )
                segments = formatted_segments

            # Create response
            total_time = time.time() - transcribe_start

            logger.info("Lightning Whisper MLX transcription complete:")
            logger.info(f"  - Model: {model}")
            logger.info(f"  - Batch size: {batch_size}")
            logger.info(f"  - Quantization: {quant or 'None'}")
            logger.info(f"  - Total characters: {len(text)}")
            logger.info(f"  - Total segments: {len(segments)}")
            logger.info(f"  - Total time: {total_time:.2f}s")
            logger.debug(f"First 200 chars: {text[:200]}...")

            result = {
                "text": text,
                "segments": segments,
                "language": result_dict.get("language", source_lang or "unknown")
                if isinstance(result_dict, dict)
                else (source_lang or "unknown"),
                "provider": "lightning-whisper-mlx",
                "model": model,
                "batch_size": batch_size,
                "quantization": quant,
            }

            # Check if translation was performed
            if isinstance(result_dict, dict) and "translation" in result_dict:
                result["translation"] = result_dict["translation"]
                result["source_language"] = source_lang or result_dict.get(
                    "language", "unknown"
                )
                result["target_language"] = target_lang or "en"

            # Final progress update
            if progress_callback:
                try:
                    progress_callback(
                        100,
                        f"Transcription complete: {len(segments)} segments, {len(text) if text else 0} characters",
                        {
                            "total_segments": len(segments),
                            "total_chars": len(text),
                            "model": model,
                            "batch_size": batch_size,
                        },
                    )
                except Exception as e:
                    _handle_progress_callback_error(e)

            return result

        except Exception as e:
            logger.opt(exception=True).error(
                f"Lightning Whisper MLX transcription failed: {str(e)}"
            )
            raise TranscriptionError(
                f"Lightning Whisper MLX transcription failed: {str(e)}"
            ) from e

    def _load_parakeet_mlx(
        self,
        model: str,
        dtype: Any,
        *,
        managed_model_dir: Optional[Union[str, os.PathLike]] = None,
        resolve_managed: bool = True,
    ) -> Any:
        """Load one parakeet-mlx model, managed store first, and keep it resident.

        Shared by the file, buffer and stream load sites (TASK-33621.110.1,
        ADR-369). A parent-resolved ``managed_model_dir`` (the hands-free
        child; its parent holds the lease) or an installed exact pin loads
        through the library's local branch with no hub call; the pin's
        artifact lease is held until this model is replaced or ``cleanup()``.
        Any other model keeps the library's own ``from_pretrained`` download.

        Args:
            model: The parakeet-mlx model name.
            dtype: MLX dtype for the resident weights.
            managed_model_dir: Directory the caller already resolved and leased.
            resolve_managed: False when the caller already resolved (the
                voice child, whose environment cannot see the profile store).

        Returns:
            The loaded model, also stored as the resident model.
        """
        with self._parakeet_mlx_model_lock:
            lease = None
            directory = None
            if managed_model_dir is not None:
                directory = validate_path_simple(managed_model_dir, require_exists=True)
            elif resolve_managed:
                from ..STT import speech_model_artifacts as speech_artifacts

                # Registered before leasing, under this lock: a Backup drain
                # that starts mid-load waits for the load, then drops it.
                speech_artifacts.resident_speech_models.register(self)
                lease = speech_artifacts.lease_managed_speech_model(
                    "parakeet-mlx", model
                )
                directory = lease.path if lease is not None else None
            try:
                if directory is None:
                    loaded = _ensure_parakeet_mlx_import()(model, dtype=dtype)
                    # from_pretrained returns lazy arrays and MLX streams are
                    # per thread: materialize here, or another thread's first
                    # transcription fails with "There is no Stream(cpu, N)".
                    import mlx.core as mx

                    mx.eval(loaded.parameters())
                else:
                    logger.info(
                        "[PARAKEET] Loading {} from the managed model store "
                        "({}; no hub access)",
                        model,
                        "leased here" if lease is not None else "leased by parent",
                    )
                    loaded = _load_parakeet_mlx_from_dir(Path(directory), dtype)
            except BaseException:
                if lease is not None:
                    try:
                        lease.close()
                    except Exception:
                        self._retired_parakeet_mlx_leases.append(lease)
                raise
            previous, self._parakeet_mlx_lease = self._parakeet_mlx_lease, lease
            self._parakeet_mlx_model = loaded
            if previous is not None:
                # An earlier call or claim may still use the old weights:
                # its lease goes only once this backend is idle.
                self._retired_parakeet_mlx_leases.append(previous)
                self._close_retired_parakeet_mlx_leases()
            return loaded

    def _close_retired_parakeet_mlx_leases(self) -> None:
        """Close replaced models' leases once no call or claim can use them."""
        with self._parakeet_mlx_model_lock:
            if self._parakeet_mlx_in_flight or self._speech_model_holds:
                return
            retired, self._retired_parakeet_mlx_leases = (
                self._retired_parakeet_mlx_leases,
                [],
            )
            for lease in retired:
                try:
                    lease.close()
                except Exception:  # noqa: BLE001 - never cost the call that ended
                    # Still held and retryable: keep it for the next idle point.
                    self._retired_parakeet_mlx_leases.append(lease)
                    logger.opt(exception=True).warning(
                        "[PARAKEET] Releasing a replaced model's lease failed"
                    )

    def release_idle_managed_speech_model(self, timeout: float) -> Optional[str]:
        """Drop a resident managed parakeet-mlx model and its lease if idle.

        Backup/Restore's pause calls this (``resident_speech_models``). A
        model still transcribing or held by a capture session is never
        dropped; the next load after the pause leases again.

        Args:
            timeout: Seconds to wait for a load that holds the model lock.

        Returns:
            ``None`` when nothing managed is resident any more, else the
            reason this holder is busy.
        """
        from ..STT import speech_model_artifacts as speech_artifacts

        if not self._parakeet_mlx_model_lock.acquire(timeout=timeout):
            return speech_artifacts.SPEECH_MODEL_LOADING
        try:
            if (
                self._parakeet_mlx_lease is None
                and not self._retired_parakeet_mlx_leases
            ):
                return None
            if self._speech_model_holds:
                return self._speech_model_holds[0]
            if self._parakeet_mlx_in_flight:
                return speech_artifacts.SPEECH_TRANSCRIPTION_RUNNING
            lease, self._parakeet_mlx_lease = self._parakeet_mlx_lease, None
            self._parakeet_mlx_model = None
            if lease is not None:
                try:
                    lease.close()
                except Exception:
                    self._retired_parakeet_mlx_leases.append(lease)
                    raise
            self._close_retired_parakeet_mlx_leases()
            if self._retired_parakeet_mlx_leases:
                raise RuntimeError("retired_speech_model_lease_release_failed")
            return None
        finally:
            self._parakeet_mlx_model_lock.release()

    def hold_speech_model(self, label: str) -> Any:
        """Claim the resident model for a capture session until ``release()``.

        Args:
            label: The reason Backup shows while the claim is held.

        Returns:
            The claim (``SpeechModelHold``).
        """
        from ..STT.speech_model_artifacts import SpeechModelHold

        return SpeechModelHold(
            self._speech_model_holds,
            self._parakeet_mlx_model_lock,
            label,
            on_release=self._close_retired_parakeet_mlx_leases,
        )

    def _parakeet_mlx_chunk_settings(
        self, kwargs: Dict[str, Any]
    ) -> tuple[float, float]:
        """Return one call's longest chunk and pause search window, in seconds."""
        config = self._parakeet_mlx_config
        chunk = kwargs.get("chunk_duration", kwargs.get("chunk_size"))
        search = kwargs.get("overlap_duration", kwargs.get("overlap"))
        try:
            chunk = float(chunk)
        except (TypeError, ValueError):
            chunk = 0.0
        if chunk <= 0:
            chunk = float(config["chunk_duration"])
        try:
            search = float(search)
        except (TypeError, ValueError):
            search = float(config["overlap_duration"])
        return chunk, max(0.0, search if search < chunk else chunk - 1.0)

    @_parakeet_mlx_in_use
    def _transcribe_with_parakeet_mlx(
        self,
        audio_path: str,
        model: Optional[str] = None,
        source_lang: Optional[str] = None,
        precision: Optional[str] = None,
        attention_type: Optional[str] = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe using Parakeet MLX (Apple Silicon optimized real-time ASR)."""

        logger.info("[PARAKEET] _transcribe_with_parakeet_mlx called")
        logger.info(f"[PARAKEET] Input audio_path: {audio_path}")
        logger.info(f"[PARAKEET] PARAKEET_MLX_AVAILABLE: {PARAKEET_MLX_AVAILABLE}")

        if not PARAKEET_MLX_AVAILABLE:
            logger.error("[PARAKEET] parakeet-mlx is not installed or not available")
            raise TranscriptionError("parakeet-mlx is not installed")

        if not os.path.exists(audio_path):
            raise TranscriptionError(
                "Parakeet MLX transcription failed: Audio file not found"
            )

        # Use configured settings or provided parameters
        model = model or self._parakeet_mlx_config["model"]
        precision = precision or self._parakeet_mlx_config["precision"]
        attention_type = attention_type or self._parakeet_mlx_config["attention_type"]

        logger.debug(f"Parakeet MLX config: {self._parakeet_mlx_config}")
        logger.debug(f"Using model: {model}, precision: {precision}")
        logger.info(
            f"Starting Parakeet MLX transcription: model={model}, precision={precision}"
        )
        transcribe_start = time.time()

        if progress_callback:
            try:
                progress_callback(
                    0,
                    f"Starting transcription with Parakeet MLX model: {model}...",
                    {"stage": "starting", "model": model, "provider": "parakeet-mlx"},
                )
            except Exception as e:
                _handle_progress_callback_error(e)

        if sf is not None:
            try:
                audio_info = sf.info(audio_path)
            except Exception:
                audio_info = None
            if audio_info is not None:
                raw_frames = getattr(audio_info, "frames", None)
                raw_duration = getattr(audio_info, "duration", None)
                empty_frames = isinstance(raw_frames, (int, float)) and raw_frames == 0
                empty_duration = (
                    isinstance(raw_duration, (int, float))
                    and float(raw_duration) == 0.0
                )
                if empty_frames or empty_duration:
                    chunk_duration, overlap_duration = (
                        self._parakeet_mlx_chunk_settings(kwargs)
                    )
                    raw_sample_rate = getattr(audio_info, "samplerate", None)
                    audio_sample_rate = (
                        int(raw_sample_rate)
                        if isinstance(raw_sample_rate, (int, float))
                        else None
                    )
                    result_dict = {
                        "text": "",
                        "segments": [],
                        "language": source_lang or "en",
                        "provider": "parakeet-mlx",
                        "model": model,
                        "precision": precision,
                        "attention_type": attention_type,
                        "chunk_size": chunk_duration,
                        "overlap": overlap_duration,
                        "sample_rate": (
                            f"{audio_sample_rate} -> 16000"
                            if audio_sample_rate and audio_sample_rate != 16000
                            else str(audio_sample_rate)
                            if audio_sample_rate
                            else "16000"
                        ),
                        "duration": 0.0,
                    }
                    logger.info(
                        "[PARAKEET] Empty audio metadata detected; skipping model load"
                    )
                    if progress_callback:
                        try:
                            progress_callback(
                                100,
                                "Transcription complete: 0 segments, 0 characters",
                                {
                                    "total_segments": 0,
                                    "total_chars": 0,
                                    "model": model,
                                },
                            )
                        except Exception as e:
                            _handle_progress_callback_error(e)
                    return result_dict

        # Lazy load Parakeet MLX model with thread safety
        logger.info("[PARAKEET] Checking if model needs to be loaded...")
        logger.info(f"[PARAKEET] Current model: {self._parakeet_mlx_model}")
        logger.info(f"[PARAKEET] Requested model: {model}")

        with self._parakeet_mlx_model_lock:
            if (
                self._parakeet_mlx_model is None
                or getattr(self._parakeet_mlx_model, "_model_name", None) != model
                or getattr(self._parakeet_mlx_model, "_precision", None) != precision
                or getattr(self._parakeet_mlx_model, "_attention_type", None)
                != attention_type
            ):
                logger.info(f"[PARAKEET] Need to load model: {model}")
                logger.info(
                    f"[PARAKEET] Model is None: {self._parakeet_mlx_model is None}"
                )
                if self._parakeet_mlx_model is not None:
                    logger.info(
                        f"[PARAKEET] Current model name: {getattr(self._parakeet_mlx_model, '_model_name', 'Unknown')}"
                    )
                    logger.info(
                        f"[PARAKEET] Current precision: {getattr(self._parakeet_mlx_model, '_precision', 'Unknown')}"
                    )
                    logger.info(
                        f"[PARAKEET] Current attention type: {getattr(self._parakeet_mlx_model, '_attention_type', 'Unknown')}"
                    )

                model_load_start = time.time()

                # Report model loading to progress callback
                if progress_callback:
                    try:
                        logger.info("[PARAKEET] Reporting model loading progress")
                        progress_callback(
                            0,
                            "Loading Parakeet MLX model (first time may take several minutes)...",
                            {
                                "stage": "model_loading",
                                "model": model,
                                "provider": "parakeet-mlx",
                            },
                        )
                    except Exception as e:
                        logger.warning(f"[PARAKEET] Progress callback error: {e}")

                try:
                    # Ensure model is a string and not None
                    if not model or not isinstance(model, str):
                        logger.error(
                            f"[PARAKEET] Invalid model value: {model} (type: {type(model)})"
                        )
                        model = "mlx-community/parakeet-tdt-0.6b-v2"
                        logger.warning(f"[PARAKEET] Using default model: {model}")

                    # Map precision to MLX dtype. In real Parakeet MLX installs, mlx is
                    # present; mocked unit tests can exercise the provider seam without it.
                    try:
                        import mlx.core as mx

                        dtype_map = {
                            "fp32": mx.float32,
                            "fp16": mx.float16,
                            "bf16": mx.bfloat16,
                            "bfloat16": mx.bfloat16,
                            "float32": mx.float32,
                            "float16": mx.float16,
                        }
                        dtype = dtype_map.get(precision, mx.bfloat16)
                    except ImportError:
                        logger.warning(
                            "mlx.core is not available; passing precision as a string to the Parakeet loader"
                        )

                        class _FallbackMLXDType(str):
                            pass

                        dtype_map = {
                            "fp32": _FallbackMLXDType("float32"),
                            "fp16": _FallbackMLXDType("float16"),
                            "bf16": _FallbackMLXDType("bfloat16"),
                            "bfloat16": _FallbackMLXDType("bfloat16"),
                            "float32": _FallbackMLXDType("float32"),
                            "float16": _FallbackMLXDType("float16"),
                        }
                        dtype = dtype_map.get(precision, _FallbackMLXDType("bfloat16"))

                    logger.info(
                        f"About to call parakeet_from_pretrained with model='{model}', dtype={dtype}"
                    )
                    logger.info(
                        "Note: First time model loading may take several minutes to download from HuggingFace..."
                    )

                    # Add detailed logging before the problematic call
                    logger.debug(f"Current working directory: {os.getcwd()}")
                    logger.debug(f"PARAKEET_MLX_AVAILABLE: {PARAKEET_MLX_AVAILABLE}")

                    logger.info("[PARAKEET] About to call parakeet_from_pretrained...")
                    logger.info(f"[PARAKEET] Model name: '{model}'")
                    logger.info(f"[PARAKEET] dtype: {dtype}")
                    logger.info(
                        "[PARAKEET] This may take several minutes on first run to download the model..."
                    )

                    # Try to update UI with download message
                    if progress_callback:
                        try:
                            progress_callback(
                                0,
                                "Downloading Parakeet model from HuggingFace (first time only, may take several minutes)...",
                                {
                                    "stage": "model_downloading",
                                    "model": model,
                                    "provider": "parakeet-mlx",
                                },
                            )
                        except Exception as e:
                            logger.warning(
                                f"[PARAKEET] Progress callback error during download: {e}"
                            )

                    # Note: We cannot use signal-based timeout in worker threads
                    # The model loading will either succeed or fail on its own
                    loaded = self._load_parakeet_mlx(model, dtype)
                    logger.info("[PARAKEET] Parakeet MLX model load completed")

                    # Store model name for cache comparison
                    loaded._model_name = model
                    loaded._precision = precision
                    loaded._attention_type = attention_type

                    model_load_time = time.time() - model_load_start
                    logger.info(
                        f"Parakeet MLX model loaded successfully in {model_load_time:.2f} seconds"
                    )

                except Exception as e:
                    logger.opt(exception=True).error(
                        f"Failed to load Parakeet MLX model: {str(e)}"
                    )
                    raise TranscriptionError(
                        f"Failed to load Parakeet MLX model: {str(e)}"
                    ) from e
            else:
                logger.info("[PARAKEET] Model already loaded, using cached model")
            # This call's own reference: a later swap cannot change it mid-file.
            parakeet_model = self._parakeet_mlx_model

        logger.info(
            "[PARAKEET] Model loading/checking complete, proceeding to transcription"
        )

        try:
            # Report progress
            if progress_callback:
                try:
                    logger.info("[PARAKEET] Reporting transcription start progress")
                    progress_callback(
                        0,
                        f"Starting transcription with Parakeet MLX model: {model}...",
                        {
                            "stage": "transcription_start",
                            "model": model,
                            "provider": "parakeet-mlx",
                        },
                    )
                except Exception as e:
                    logger.warning(
                        f"[PARAKEET] Progress callback error at transcription start: {e}"
                    )
                    _handle_progress_callback_error(e)

            logger.info("Starting Parakeet MLX transcription")
            logger.info(f"  Audio file: {audio_path}")
            logger.info(f"  Model: {model}")
            logger.info(f"  Precision: {precision}")

            # Check audio duration if soundfile is available
            audio_duration = None
            audio_sample_rate = None
            chunk_duration, overlap_duration = self._parakeet_mlx_chunk_settings(kwargs)
            auto_chunk_threshold = kwargs.get(
                "auto_chunk_threshold",
                self._parakeet_mlx_config["auto_chunk_threshold"],
            )
            audio_data = None

            if sf is not None:
                try:
                    audio_info = sf.info(audio_path)
                    raw_duration = getattr(audio_info, "duration", None)
                    raw_sample_rate = getattr(audio_info, "samplerate", None)
                    if isinstance(raw_duration, (int, float)):
                        audio_duration = float(raw_duration)
                    if isinstance(raw_sample_rate, (int, float)):
                        audio_sample_rate = int(raw_sample_rate)
                except Exception as e:
                    logger.warning(f"Could not get audio info: {e}")

                try:
                    audio_data, read_sample_rate = sf.read(audio_path)
                    if isinstance(read_sample_rate, (int, float)):
                        audio_sample_rate = int(read_sample_rate)
                    if audio_duration is None and audio_sample_rate:
                        try:
                            audio_duration = len(audio_data) / audio_sample_rate
                        except (TypeError, ValueError, ZeroDivisionError):
                            audio_duration = None
                except Exception as e:
                    raise TranscriptionError(f"Could not load audio file: {e}") from e

            if audio_duration is not None:
                logger.info(f"  Audio duration: {audio_duration:.2f} seconds")
            if audio_sample_rate is not None:
                logger.info(f"  Sample rate: {audio_sample_rate} Hz")

            transcribe_audio_start = time.time()

            # Determine if we should use chunking
            use_chunking = False
            chunk_threshold = min(float(auto_chunk_threshold), chunk_duration)
            if audio_duration and audio_duration > chunk_threshold:
                use_chunking = True
                # Use safe formatting for potentially mocked values
                try:
                    logger.info(
                        f"Audio duration ({audio_duration:.1f}s) exceeds threshold ({auto_chunk_threshold:.1f}s), will use chunking"
                    )
                except (TypeError, ValueError):
                    logger.info(
                        f"Audio duration ({audio_duration}s) exceeds threshold ({auto_chunk_threshold}s), will use chunking"
                    )

            # Transcribe the audio
            logger.info(f"Starting actual transcription of audio file: {audio_path}")
            audio_exists = os.path.exists(audio_path)
            try:
                audio_size = os.path.getsize(audio_path) if audio_exists else "N/A"
            except OSError as e:
                logger.debug(f"Could not read audio file size for {audio_path}: {e}")
                audio_size = "N/A"
            logger.info(f"File exists: {audio_exists}, size: {audio_size} bytes")

            if use_chunking and hasattr(parakeet_model, "transcribe"):
                spans = _pause_chunk_spans(
                    audio_data, audio_sample_rate, chunk_duration, overlap_duration
                )
                logger.info(
                    f"Transcribing {len(spans)} chunks of at most {chunk_duration}s, split at pauses"
                )
                chunk_texts = []
                chunk_sentences = []
                previous_end = 0.0
                with tempfile.TemporaryDirectory(
                    ignore_cleanup_errors=True
                ) as chunk_dir:
                    chunk_path = os.path.join(chunk_dir, "chunk.wav")
                    for index, (start, end) in enumerate(spans):
                        start_time = start / audio_sample_rate
                        end_time = end / audio_sample_rate
                        # A failed write must fail the call: transcribing the whole
                        # file in this chunk's place would repeat all of it.
                        sf.write(chunk_path, audio_data[start:end], audio_sample_rate)
                        chunk_result = parakeet_model.transcribe(chunk_path)
                        chunk_text = (
                            chunk_result.text
                            if hasattr(chunk_result, "text")
                            else str(chunk_result)
                        ) or ""
                        chunk_texts.append(chunk_text)
                        sentences = getattr(chunk_result, "sentences", None)
                        if not isinstance(sentences, (list, tuple)) or not sentences:
                            whole = SimpleNamespace(
                                start=0.0, end=end_time - start_time, text=chunk_text
                            )
                            sentences = [whole] if chunk_text else []
                        for sentence in sentences:
                            # Decoded times can run past the chunk; keep them ordered.
                            sentence_start = min(
                                max(previous_end, start_time + sentence.start), end_time
                            )
                            previous_end = min(
                                max(sentence_start, start_time + sentence.end), end_time
                            )
                            chunk_sentences.append(
                                SimpleNamespace(
                                    start=sentence_start,
                                    end=previous_end,
                                    text=sentence.text,
                                )
                            )

                        if progress_callback:
                            try:
                                progress = 10 + ((index + 1) / max(1, len(spans))) * 80
                                progress_callback(
                                    progress,
                                    f"Transcribed chunk {index + 1}/{len(spans)}",
                                    {
                                        "stage": "chunk_transcribed",
                                        "chunk": index + 1,
                                        "total_chunks": len(spans),
                                    },
                                )
                            except Exception as e:
                                _handle_progress_callback_error(e)

                result = SimpleNamespace(
                    text=" ".join(text for text in chunk_texts if text),
                    sentences=chunk_sentences,
                    duration=audio_duration,
                )
                logger.info("Chunked transcription completed successfully")
            else:
                # Regular transcription
                logger.info("Starting regular transcription...")
                result = parakeet_model.transcribe(audio_path)
                logger.info("Regular transcription completed successfully")

            transcribe_audio_time = time.time() - transcribe_audio_start
            try:
                logger.info(
                    f"Parakeet MLX transcription completed in {transcribe_audio_time:.2f} seconds"
                )
            except (TypeError, ValueError):
                logger.info(
                    f"Parakeet MLX transcription completed in {transcribe_audio_time} seconds"
                )

            # Extract text from result
            text = result.text if hasattr(result, "text") else str(result)

            # Handle None result
            if text is None:
                logger.warning("Parakeet MLX returned None text result")
                text = ""

            # Parakeet MLX provides sentence-level timestamps
            segments = []
            result_sentences = getattr(result, "sentences", None)
            if isinstance(result_sentences, (list, tuple)) and result_sentences:
                for sentence in result_sentences:
                    segment_dict = {
                        "start": sentence.start if hasattr(sentence, "start") else 0.0,
                        "end": sentence.end if hasattr(sentence, "end") else 0.0,
                        "text": sentence.text.strip()
                        if hasattr(sentence, "text")
                        else str(sentence),
                        "Time_Start": sentence.start
                        if hasattr(sentence, "start")
                        else 0.0,
                        "Time_End": sentence.end if hasattr(sentence, "end") else 0.0,
                        "Text": sentence.text.strip()
                        if hasattr(sentence, "text")
                        else str(sentence),
                    }
                    segments.append(segment_dict)
            else:
                # No sentence-level timing; synthesize a segment only for nonempty text.
                if text:
                    segment_end = (
                        float(audio_duration)
                        if isinstance(audio_duration, (int, float))
                        else 0.0
                    )
                    segments = [
                        {
                            "start": 0.0,
                            "end": segment_end,
                            "text": text,
                            "Time_Start": 0.0,
                            "Time_End": segment_end,
                            "Text": text,
                        }
                    ]
                else:
                    # Empty audio/text should have no segments
                    segments = []

            # Create response
            total_time = time.time() - transcribe_start

            logger.info("Parakeet MLX transcription complete:")
            logger.info(f"  - Model: {model}")
            logger.info(f"  - Precision: {precision}")
            logger.info(f"  - Total characters: {len(text) if text else 0}")
            logger.info(f"  - Total segments: {len(segments)}")
            try:
                logger.info(f"  - Total time: {total_time:.2f}s")
            except (TypeError, ValueError):
                logger.info(f"  - Total time: {total_time}s")

            # Calculate speed if we have duration info
            if hasattr(result, "duration"):
                try:
                    speed = result.duration / total_time
                    logger.info(f"  - Speed: {speed:.2f}x realtime")
                except (TypeError, ValueError, ZeroDivisionError):
                    logger.info("  - Speed: Unable to calculate")

            if text:
                logger.debug(f"First 200 chars: {text[:200]}...")
            else:
                logger.debug("No text content in transcription result")

            result_dict = {
                "text": text,
                "segments": segments,
                "language": source_lang or "en",  # Parakeet is English-only
                "provider": "parakeet-mlx",
                "model": model,
                "precision": precision,
                "attention_type": attention_type,
                "chunk_size": chunk_duration,
                "overlap": overlap_duration,
            }

            # Add sample rate info if available
            if audio_sample_rate and audio_sample_rate != 16000:
                result_dict["sample_rate"] = f"{audio_sample_rate} -> 16000"
            elif audio_sample_rate:
                result_dict["sample_rate"] = str(audio_sample_rate)
            else:
                result_dict["sample_rate"] = "16000"

            # Add duration if available
            if hasattr(result, "duration"):
                result_dict["duration"] = result.duration

            # Final progress update
            if progress_callback:
                try:
                    progress_callback(
                        100,
                        f"Transcription complete: {len(segments)} segments, {len(text) if text else 0} characters",
                        {
                            "total_segments": len(segments),
                            "total_chars": len(text) if text else 0,
                            "model": model,
                        },
                    )
                except Exception as e:
                    _handle_progress_callback_error(e)

            return result_dict

        except Exception as e:
            error_msg = str(e)
            logger.opt(exception=True).error(
                f"Parakeet MLX transcription failed: {error_msg}"
            )

            # Check if this is a memory allocation error
            if (
                "metal::malloc" in error_msg.lower()
                or "buffer size" in error_msg.lower()
            ):
                logger.warning(
                    "Memory allocation error detected, suggesting fallback to another provider"
                )

                # Add information about the error type
                raise TranscriptionError(
                    f"Parakeet MLX transcription failed due to memory allocation error: {error_msg}\n"
                    f"Consider using a different provider (e.g., 'faster-whisper' or 'lightning-whisper-mlx') "
                    f"or processing smaller audio segments."
                ) from e
            else:
                raise TranscriptionError(
                    f"Parakeet MLX transcription failed: {error_msg}"
                ) from e

    def _transcribe_with_remote_whisper(
        self,
        audio_path: str,
        model: Optional[str] = None,
        language: Optional[str] = None,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Transcribe audio using a remote OpenAI Whisper API compatible endpoint.

        Args:
            audio_path: Path to audio file
            model: Model name (e.g., 'whisper-1')
            language: Language code for transcription
            progress_callback: Optional callback for progress updates

        Returns:
            Dict with 'text' and 'segments' keys
        """
        logger.info(f"Starting remote whisper transcription: {audio_path}")
        transcribe_start = time.time()

        # Report progress
        if progress_callback:
            try:
                progress_callback(
                    0,
                    f"Starting transcription with remote Whisper model: {model or 'whisper-1'}...",
                    {
                        "stage": "transcription_start",
                        "model": model or "whisper-1",
                        "provider": "remote-whisper",
                    },
                )
            except Exception as e:
                _handle_progress_callback_error(e)

        # Get configuration
        from ..config import get_cli_setting, without_ciphertext
        from ..Utils.egress import (
            MAX_FETCH_BYTES_PAGE,
            check_url_or_raise,
            log_origin,
            origin_set,
            read_bounded_requests_response,
        )
        from ..Utils.tls_trust import requests_verify

        remote_config = get_cli_setting("transcription.remote_whisper", {})

        if not remote_config.get("enabled", False):
            raise ValueError(
                "Remote whisper is not enabled in configuration. Set transcription.remote_whisper.enabled = true"
            )

        api_endpoint = remote_config.get(
            "api_endpoint", "http://localhost:8000/v1/audio/transcriptions"
        )
        api_key_env_var = remote_config.get("api_key_env_var", "REMOTE_WHISPER_API_KEY")
        # TASK-34100.4 AC #10: a key still `enc:` reads as absent, so the env
        # var below is used and ciphertext is never sent as the bearer.
        api_key = without_ciphertext(remote_config.get("api_key", ""), "")

        # Get API key from environment if specified
        if api_key_env_var and not api_key:
            api_key = os.environ.get(api_key_env_var, "")
        # TASK-34100.13: setup's "Cloud — OpenAI Whisper" points this at
        # OpenAI without copying the key; reuse the OpenAI provider's key.
        if not api_key:
            api_key = _openai_key_for_endpoint(api_endpoint)

        timeout = remote_config.get("timeout", 300)
        response_format = remote_config.get("response_format", "json")
        temperature = remote_config.get("temperature", 0.0)
        prompt = remote_config.get("prompt", "")

        # Use provided model or fall back to config
        model = model or remote_config.get("model", "whisper-1")
        endpoint_label = log_origin(api_endpoint)

        logger.debug(
            f"Remote whisper config: endpoint={endpoint_label}, model={model}, format={response_format}"
        )

        # Progress callback
        if progress_callback:
            progress_callback(
                10, "Preparing audio file for upload", {"stage": "preparing"}
            )

        try:
            # Read audio file
            with open(audio_path, "rb") as audio_file:
                files = {
                    "file": (os.path.basename(audio_path), audio_file, "audio/wav")
                }

                # Prepare form data
                data = {"model": model, "response_format": response_format}

                if language:
                    data["language"] = language

                if temperature > 0:
                    data["temperature"] = str(temperature)

                if prompt:
                    data["prompt"] = prompt

                # Add any additional parameters from config
                additional_params = remote_config.get("additional_params", {})
                if isinstance(additional_params, dict):
                    data.update(additional_params)

                # Prepare headers
                headers = {}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"

                logger.info(f"Sending request to {endpoint_label}")
                if progress_callback:
                    progress_callback(
                        20,
                        f"Uploading audio to remote server for {model or 'whisper-1'} transcription",
                        {
                            "stage": "uploading",
                            "model": model or "whisper-1",
                            "provider": "remote-whisper",
                        },
                    )

                check_url_or_raise(api_endpoint, trusted_origins=origin_set(api_endpoint))
                # Make request
                response = requests.post(
                    api_endpoint,
                    files=files,
                    data=data,
                    headers=headers,
                    timeout=timeout,
                    allow_redirects=False,
                    verify=requests_verify(),
                    stream=True,
                )
                read_bounded_requests_response(
                    response, max_bytes=MAX_FETCH_BYTES_PAGE, url=api_endpoint
                )

                if progress_callback:
                    progress_callback(
                        80, "Processing server response", {"stage": "processing"}
                    )

                # Check response
                if response.status_code != 200:
                    error_detail = response.text
                    logger.error(
                        f"Remote whisper API error: {response.status_code} - {error_detail}"
                    )
                    raise TranscriptionError(
                        f"Remote whisper API returned {response.status_code}: {error_detail}"
                    )

                # Parse response based on format
                if response_format == "json" or response_format == "verbose_json":
                    result_data = response.json()

                    # Handle different response structures
                    if "text" in result_data:
                        text = result_data["text"]
                    elif "transcription" in result_data:
                        text = result_data["transcription"]
                    else:
                        text = str(result_data)

                    # Extract segments if available
                    segments = []
                    if "segments" in result_data:
                        for seg in result_data["segments"]:
                            segment = {
                                "start": seg.get("start", 0.0),
                                "end": seg.get("end", 0.0),
                                "text": seg.get("text", ""),
                                "Time_Start": seg.get("start", 0.0),
                                "Time_End": seg.get("end", 0.0),
                                "Text": seg.get("text", ""),
                            }
                            segments.append(segment)
                    elif text:
                        # No segments, create a single segment
                        segments = [
                            {
                                "start": 0.0,
                                "end": 0.0,
                                "text": text,
                                "Time_Start": 0.0,
                                "Time_End": 0.0,
                                "Text": text,
                            }
                        ]

                    # Get language if provided
                    detected_language = result_data.get(
                        "language", language or "unknown"
                    )

                else:
                    # Plain text response
                    text = response.text.strip()
                    segments = (
                        [
                            {
                                "start": 0.0,
                                "end": 0.0,
                                "text": text,
                                "Time_Start": 0.0,
                                "Time_End": 0.0,
                                "Text": text,
                            }
                        ]
                        if text
                        else []
                    )
                    detected_language = language or "unknown"

                # Calculate timing
                total_time = time.time() - transcribe_start

                logger.info("Remote whisper transcription complete:")
                logger.info(f"  - Endpoint: {endpoint_label}")
                logger.info(f"  - Model: {model}")
                logger.info(f"  - Total characters: {len(text)}")
                logger.info(f"  - Total segments: {len(segments)}")
                logger.info(f"  - Total time: {total_time:.2f}s")

                if text:
                    logger.debug(f"First 200 chars: {text[:200]}...")

                # Final progress
                if progress_callback:
                    progress_callback(
                        100,
                        f"Transcription complete: {len(segments)} segments, {len(text)} characters",
                        {
                            "total_segments": len(segments),
                            "total_chars": len(text),
                            "model": model,
                        },
                    )

                return {
                    "text": text,
                    "segments": segments,
                    "language": detected_language,
                    "provider": "remote-whisper",
                    "model": model,
                    "endpoint": api_endpoint,
                    "response_format": response_format,
                }

        except requests.exceptions.Timeout:
            error_msg = f"Remote whisper request timed out after {timeout} seconds"
            logger.error(error_msg)
            raise TranscriptionError(error_msg)
        except requests.exceptions.ConnectionError as e:
            error_msg = f"Failed to connect to remote whisper endpoint: {str(e)}"
            logger.error(error_msg)
            raise TranscriptionError(error_msg)
        except requests.exceptions.RequestException as e:
            error_msg = f"Remote whisper request failed: {str(e)}"
            logger.error(error_msg)
            raise TranscriptionError(error_msg)
        except Exception as e:
            error_msg = f"Remote whisper transcription failed: {str(e)}"
            logger.opt(exception=True).error(error_msg)
            raise TranscriptionError(error_msg) from e

    def get_available_providers(self) -> List[str]:
        """Get list of available transcription providers based on installed dependencies."""
        logger.debug("Checking available transcription providers...")
        providers = []

        if ONNX_ASR_AVAILABLE:
            providers.append("parakeet-onnx")
            logger.debug("parakeet-onnx is available")

        if PARAKEET_MLX_AVAILABLE:
            providers.append("parakeet-mlx")
            logger.debug("parakeet-mlx is available (Real-time ASR for Apple Silicon)")

        if LIGHTNING_WHISPER_AVAILABLE:
            providers.append("lightning-whisper-mlx")
            logger.debug("lightning-whisper-mlx is available (Apple Silicon optimized)")

        if FASTER_WHISPER_AVAILABLE:
            providers.append("faster-whisper")
            logger.debug("faster-whisper is available")

        if QWEN2AUDIO_AVAILABLE:
            providers.append("qwen2audio")
            logger.debug("qwen2audio is available")

        if NEMO_AVAILABLE:
            providers.extend(["parakeet", "canary"])
            logger.debug("parakeet and canary are available (NeMo installed)")

        # Remote whisper is always available (requires only requests library)
        providers.append("remote-whisper")
        logger.debug("remote-whisper is available (OpenAI API compatible)")

        logger.info(f"Available transcription providers: {providers}")
        return providers

    def list_available_models(
        self, provider: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """List available models for each provider."""
        logger.debug(f"Listing available models for provider: {provider or 'all'}")

        models = {}

        if ONNX_ASR_AVAILABLE:
            models["parakeet-onnx"] = ["nemo-parakeet-tdt-0.6b-v2"]

        if PARAKEET_MLX_AVAILABLE:
            models["parakeet-mlx"] = [
                "mlx-community/parakeet-tdt-0.6b-v2",  # Default model
                # Additional models can be added here as they become available
            ]

        if LIGHTNING_WHISPER_AVAILABLE:
            models["lightning-whisper-mlx"] = [
                "tiny",
                "tiny.en",
                "base",
                "base.en",
                "small",
                "small.en",
                "medium",
                "medium.en",
                "large-v1",
                "large-v2",
                "large-v3",
                "large",
                "distil-large-v2",
                "distil-medium.en",
                "distil-small.en",
                "distil-large-v3",
            ]

        if FASTER_WHISPER_AVAILABLE:
            logger.debug(
                "FASTER_WHISPER_AVAILABLE is True, adding faster-whisper models"
            )
            models["faster-whisper"] = [
                "tiny",
                "tiny.en",
                "base",
                "base.en",
                "small",
                "small.en",
                "medium",
                "medium.en",
                "large-v1",
                "large-v2",
                "large-v3",
                "large",
                "distil-large-v2",
                "distil-medium.en",
                "distil-small.en",
                "distil-large-v3",
                "deepdml/faster-distil-whisper-large-v3.5",
                "deepdml/faster-whisper-large-v3-turbo-ct2",
                "nyrahealth/faster_CrisperWhisper",
            ]

        if QWEN2AUDIO_AVAILABLE:
            models["qwen2audio"] = ["Qwen2-Audio-7B-Instruct"]

        if NEMO_AVAILABLE:
            models["parakeet"] = [
                "nvidia/parakeet-tdt-1.1b",
                "nvidia/parakeet-rnnt-1.1b",
                "nvidia/parakeet-ctc-1.1b",
                "nvidia/parakeet-tdt-0.6b",
                "nvidia/parakeet-rnnt-0.6b",
                "nvidia/parakeet-ctc-0.6b",
                "nvidia/parakeet-tdt-0.6b-v2",
            ]
            models["canary"] = ["nvidia/canary-1b-flash", "nvidia/canary-1b"]

        # Remote whisper models depend on the server, but we'll list common ones
        models["remote-whisper"] = [
            "whisper-1",  # OpenAI's model
            "whisper-large-v3",
            "whisper-large-v2",
            "whisper-medium",
            "whisper-small",
            "whisper-base",
            "whisper-tiny",
            "custom",  # For user-defined models
        ]

        if provider:
            result = {provider: models.get(provider, [])}
            logger.info(
                f"Available models for {provider}: {len(result[provider])} models"
            )
            return result

        total_models = sum(len(m) for m in models.values())
        logger.info(f"Total available models across all providers: {total_models}")
        return models

    def _transcribe_buffer_with_faster_whisper(
        self,
        audio_data: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
        model: Optional[str],
        language: Optional[str],
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe audio buffer directly with faster-whisper."""
        logger.info("Using faster-whisper for direct buffer transcription")

        if not NUMPY_AVAILABLE:
            raise TranscriptionError("NumPy is required for buffer transcription")

        # Convert bytes to numpy array
        if sample_width == 2:  # 16-bit
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
        elif sample_width == 1:  # 8-bit
            audio_array = np.frombuffer(audio_data, dtype=np.int8)
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")

        # Convert to float32 and normalize
        audio_array = audio_array.astype(np.float32)
        if sample_width == 2:
            audio_array = audio_array / 32768.0
        else:  # 8-bit
            audio_array = audio_array / 128.0

        # Handle multi-channel audio
        if channels > 1:
            # Reshape and average channels for mono
            audio_array = audio_array.reshape(-1, channels).mean(axis=1)

        # Resample to 16kHz if needed (faster-whisper expects 16kHz)
        if sample_rate != 16000:
            # Simple resampling - for production use a proper resampling library
            logger.warning(
                f"Resampling from {sample_rate}Hz to 16000Hz using simple interpolation"
            )
            # This is a basic resampling that may not be high quality
            # Consider using scipy.signal.resample or librosa.resample for better quality
            ratio = 16000 / sample_rate
            new_length = int(len(audio_array) * ratio)
            x_old = np.linspace(0, len(audio_array) - 1, len(audio_array))
            x_new = np.linspace(0, len(audio_array) - 1, new_length)
            audio_array = np.interp(x_new, x_old, audio_array)

        # Get model configuration
        model = model or self.config.get("default_model", "base")
        language = language or self.config.get("default_language", "en")
        local_files_only = kwargs.pop("local_files_only", False)

        # Load model - use the same logic as in _transcribe_with_faster_whisper
        cache_key = f"faster-whisper-{model}"

        # Ensure thread safety when accessing model cache
        with self._model_cache_lock:
            if cache_key not in self._model_cache:
                logger.info(f"Loading Whisper model: {model}")
                model_load_start = time.time()
                try:
                    with protect_file_descriptors():
                        self._model_cache[cache_key] = WhisperModel(
                            model,
                            device=self.config["device"],
                            compute_type=self.config["compute_type"],
                            download_root=None,
                            local_files_only=local_files_only,
                        )
                    model_load_time = time.time() - model_load_start
                    logger.info(
                        f"Whisper model loaded successfully in {model_load_time:.2f} seconds"
                    )
                except Exception as e:
                    logger.error(f"Failed to load Whisper model: {e}")
                    raise TranscriptionError(f"Failed to load model: {str(e)}") from e

            whisper_model = self._model_cache[cache_key]

        # Transcribe
        try:
            segments_generator, info = whisper_model.transcribe(
                audio_array,
                language=language,
                task=kwargs.get("task", "transcribe"),
                beam_size=kwargs.get("beam_size", 5),
                best_of=kwargs.get("best_of", 5),
                patience=kwargs.get("patience", 1.0),
                temperature=kwargs.get("temperature", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
                compression_ratio_threshold=kwargs.get(
                    "compression_ratio_threshold", 2.4
                ),
                log_prob_threshold=kwargs.get("log_prob_threshold", -1.0),
                no_speech_threshold=kwargs.get("no_speech_threshold", 0.6),
                condition_on_previous_text=kwargs.get(
                    "condition_on_previous_text", True
                ),
                vad_filter=kwargs.get("vad_filter", True),
                vad_parameters=kwargs.get("vad_parameters", None),
            )

            # Process segments
            segments = []
            full_text = []

            # Wrap segment processing to handle cancellation
            try:
                for segment in segments_generator:
                    seg_dict = {
                        "start": segment.start,
                        "end": segment.end,
                        "text": segment.text,
                        "Time_Start": segment.start,
                        "Time_End": segment.end,
                        "Text": segment.text,
                    }
                    segments.append(seg_dict)
                    full_text.append(segment.text)
            except Exception as e:
                from ..Local_Ingestion.audio_processing import AudioTranscriptionError

                if (
                    isinstance(e, AudioTranscriptionError)
                    or "cancelled by user" in str(e).lower()
                ):
                    logger.warning(
                        f"Buffer transcription cancelled by user: {type(e).__name__}: {e}"
                    )
                    # Return partial result
                    text = " ".join(full_text) + " [CANCELLED]"
                    return {"text": text, "segments": segments, "status": "cancelled"}
                else:
                    raise

            text = " ".join(full_text)

            logger.info(
                f"Buffer transcription complete: {len(segments)} segments, {len(text)} characters"
            )

            return {
                "text": text,
                "segments": segments,
                "language": info.language if hasattr(info, "language") else language,
                "provider": "faster-whisper",
                "model": model,
                "buffer_transcription": True,
            }

        except Exception as e:
            logger.error(f"Faster-whisper buffer transcription failed: {e}")
            raise TranscriptionError(f"Buffer transcription failed: {str(e)}") from e

    def _transcribe_buffer_with_qwen2audio(
        self,
        audio_data: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
        language: Optional[str],
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe audio buffer directly with Qwen2Audio."""
        logger.info("Using Qwen2Audio for direct buffer transcription")
        _ensure_qwen2audio_imports()

        if not NUMPY_AVAILABLE:
            raise TranscriptionError("NumPy is required for buffer transcription")

        # Convert bytes to numpy array
        if sample_width == 2:  # 16-bit
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
        elif sample_width == 1:  # 8-bit
            audio_array = np.frombuffer(audio_data, dtype=np.int8)
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")

        # Convert to float32 and normalize
        audio_array = audio_array.astype(np.float32)
        if sample_width == 2:
            audio_array = audio_array / 32768.0
        else:  # 8-bit
            audio_array = audio_array / 128.0

        # Handle multi-channel audio
        if channels > 1:
            # Reshape and average channels for mono
            audio_array = audio_array.reshape(-1, channels).mean(axis=1)

        # Lazy load Qwen2Audio models
        if self._qwen_processor is None or self._qwen_model is None:
            try:
                with protect_file_descriptors():
                    model_id = "Qwen/Qwen2-Audio-7B-Instruct"
                    self._qwen_processor = AutoProcessor.from_pretrained(
                        model_id, trust_remote_code=True
                    )
                    self._qwen_model = (
                        Qwen2AudioForConditionalGeneration.from_pretrained(
                            model_id,
                            device_map="auto",
                            torch_dtype="auto",
                            trust_remote_code=True,
                        )
                    )
                    logger.info(f"Loaded Qwen2Audio model: {model_id}")
            except Exception as e:
                logger.error(f"Failed to load Qwen2Audio model: {e}")
                raise TranscriptionError(
                    f"Failed to load Qwen2Audio model: {str(e)}"
                ) from e

        # Prepare prompt for transcription
        prompt_text = (
            "System: You are a transcription model.\n"
            "User: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
            "Please transcribe the speech in the audio.\n"
            "Assistant: I'll transcribe the speech for you.\n\n"
        )

        # Process audio with the processor
        inputs = self._qwen_processor(
            text=prompt_text,
            audios=audio_array,
            return_tensors="pt",
            sampling_rate=sample_rate,
        )

        # Move inputs to device
        if hasattr(self._qwen_model, "device"):
            inputs = {
                k: v.to(self._qwen_model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }

        # Generate transcription
        with torch.no_grad():
            generate_ids = self._qwen_model.generate(**inputs, max_length=512)

        # Decode the output
        output_text = self._qwen_processor.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        # Extract transcription from the assistant's response
        if "Assistant:" in output_text:
            text = output_text.split("Assistant:")[-1].strip()
        else:
            text = output_text.strip()

        # Create segments
        segments = [
            {
                "start": 0.0,
                "end": len(audio_array) / sample_rate,
                "text": text,
                "Time_Start": 0.0,
                "Time_End": len(audio_array) / sample_rate,
                "Text": text,
            }
        ]

        logger.info(f"Qwen2Audio buffer transcription complete: {len(text)} characters")

        return {
            "text": text,
            "segments": segments,
            "language": language or "unknown",
            "provider": "qwen2audio",
            "model": "Qwen2-Audio-7B-Instruct",
            "buffer_transcription": True,
        }

    @_parakeet_mlx_in_use
    def _transcribe_buffer_with_parakeet_mlx(
        self,
        audio_data: bytes,
        sample_rate: int,
        channels: int,
        sample_width: int,
        model: Optional[str],
        language: Optional[str],
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe audio buffer directly with Parakeet MLX."""
        logger.info("Using Parakeet MLX for direct buffer transcription")

        if not NUMPY_AVAILABLE:
            raise TranscriptionError("NumPy is required for buffer transcription")

        # Convert bytes to numpy array
        if sample_width == 2:  # 16-bit
            audio_array = np.frombuffer(audio_data, dtype=np.int16)
        elif sample_width == 1:  # 8-bit
            audio_array = np.frombuffer(audio_data, dtype=np.int8)
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")

        # Convert to float32 and normalize
        audio_array = audio_array.astype(np.float32)
        if sample_width == 2:
            audio_array = audio_array / 32768.0
        else:  # 8-bit
            audio_array = audio_array / 128.0

        # Handle multi-channel audio
        if channels > 1:
            # Reshape and average channels for mono
            audio_array = audio_array.reshape(-1, channels).mean(axis=1)

        # Resample to 16kHz if needed (Parakeet expects 16kHz)
        if sample_rate != 16000:
            logger.warning(
                f"Resampling from {sample_rate}Hz to 16000Hz using simple interpolation"
            )
            ratio = 16000 / sample_rate
            new_length = int(len(audio_array) * ratio)
            x_old = np.linspace(0, len(audio_array) - 1, len(audio_array))
            x_new = np.linspace(0, len(audio_array) - 1, new_length)
            audio_array = np.interp(x_new, x_old, audio_array)

        # Get model
        model_name = model or self._parakeet_mlx_config["model"]

        # Load model if needed
        with self._parakeet_mlx_model_lock:
            if (
                self._parakeet_mlx_model is None
                or getattr(self._parakeet_mlx_model, "_model_name", None) != model_name
            ):
                logger.info(f"Loading Parakeet MLX model: {model_name}")

                try:
                    import mlx.core as mx

                    # Map precision to MLX dtype
                    dtype_map = {
                        "fp32": mx.float32,
                        "fp16": mx.float16,
                        "bf16": mx.bfloat16,
                        "bfloat16": mx.bfloat16,
                        "float32": mx.float32,
                        "float16": mx.float16,
                    }

                    precision = self._parakeet_mlx_config["precision"]
                    dtype = dtype_map.get(precision, mx.bfloat16)

                    loaded = self._load_parakeet_mlx(model_name, dtype)
                    loaded._model_name = model_name
                    logger.info(f"Loaded Parakeet MLX model: {model_name}")

                except Exception as e:
                    logger.error(f"Failed to load Parakeet MLX model: {e}")
                    raise TranscriptionError(f"Failed to load model: {str(e)}") from e
            parakeet_model = self._parakeet_mlx_model

        # Transcribe. The installed parakeet-mlx package's `transcribe()`
        # takes a file path -- internally it does `Path(path)` then
        # `load_audio(...)` -- it does NOT accept a numpy array (confirmed
        # against the installed package and reproduced live: "argument
        # should be a str or an os.PathLike object where __fspath__ returns
        # a str, not 'ndarray'"). `audio_array` above is already float32,
        # mono, resampled to 16kHz, so it only needs to be written out as a
        # standard 16-bit PCM WAV; the `astype(int16)` here exactly inverts
        # the `/ 32768.0` normalization above (both are divisions/
        # multiplications by an exact power of two, so this round-trip does
        # not lose precision for real int16 input).
        tmp_path: Optional[str] = None
        try:
            pcm = np.clip(np.round(audio_array * 32768.0), -32768, 32767).astype(
                np.int16
            )
            # `prefix` identifies these files as ours in a temp-dir listing;
            # review Finding 3 (PR #1171): a crash between here and the
            # `finally` below leaves raw microphone audio on disk, so a
            # recognizable name is what makes a future stale-file sweep (out
            # of scope for this fix) possible at all.
            with tempfile.NamedTemporaryFile(
                prefix="parakeet_mlx_", suffix=".wav", delete=False
            ) as tmp_file:
                tmp_path = tmp_file.name
                # Best-effort: restrict to owner-only before any audio is
                # written, not after. POSIX-only concern -- `chmod` can raise
                # on Windows (no POSIX mode bits), so a failure here must
                # never abort a transcription that would otherwise succeed.
                try:
                    os.chmod(tmp_path, 0o600)
                except OSError:
                    logger.debug(
                        f"Could not chmod temporary Parakeet MLX WAV "
                        f"{tmp_path} to 0o600 (non-POSIX filesystem?)"
                    )
                # Write through the SAME handle the file was created with,
                # rather than closing it and reopening by path -- the old
                # code did exactly that (create+close, then a separate
                # `wave.open(tmp_path, "wb")`), leaving an empty file at a
                # predictable, default-permission path for the gap between
                # the two calls. `wave.open` accepts a file object directly
                # and does not close it (only a path-opened `Wave_write`
                # does), so this `tmp_file` is still ours to flush and close
                # via the enclosing `with`.
                with wave.open(tmp_file, "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(16000)
                    wav_file.writeframes(pcm.tobytes())
                tmp_file.flush()

            result = parakeet_model.transcribe(tmp_path)

            # Extract text
            text = result.text if hasattr(result, "text") else str(result)

            # Create segments
            segments = [
                {
                    "start": 0.0,
                    "end": len(audio_array) / 16000,  # Using 16kHz
                    "text": text,
                    "Time_Start": 0.0,
                    "Time_End": len(audio_array) / 16000,
                    "Text": text,
                }
            ]

            logger.info(
                f"Parakeet MLX buffer transcription complete: {len(text)} characters"
            )

            return {
                "text": text,
                "segments": segments,
                "language": language or "en",
                "provider": "parakeet-mlx",
                "model": model_name,
                "buffer_transcription": True,
            }

        except Exception as e:
            logger.error(f"Parakeet MLX buffer transcription failed: {e}")
            raise TranscriptionError(f"Buffer transcription failed: {str(e)}") from e
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError as cleanup_error:
                    logger.warning(
                        f"Failed to clean up temporary Parakeet MLX WAV "
                        f"{tmp_path}: {cleanup_error}"
                    )

    def get_device_info(self) -> Dict[str, Any]:
        """Get information about available compute devices."""
        logger.debug("Getting compute device information...")
        _ensure_torch_import()

        info = {
            "cpu": True,
            "cuda": False,
            "mps": False,  # Apple Silicon
        }

        if torch and hasattr(torch, "cuda"):
            info["cuda"] = torch.cuda.is_available()
            if info["cuda"]:
                info["cuda_device_count"] = torch.cuda.device_count()
                info["cuda_device_name"] = torch.cuda.get_device_name(0)
                logger.info(
                    f"CUDA available: {info['cuda_device_count']} device(s), primary: {info['cuda_device_name']}"
                )
            else:
                logger.debug("CUDA not available")

        if torch and hasattr(torch.backends, "mps"):
            info["mps"] = torch.backends.mps.is_available()
            if info["mps"]:
                logger.info("Apple Silicon MPS available")
            else:
                logger.debug("Apple Silicon MPS not available")

        logger.debug(f"Device info: {info}")
        return info

    def is_diarization_available(self) -> bool:
        """Check if speaker diarization is available."""
        if self._diarization_service is None:
            try:
                from .diarization_service import DiarizationService

                temp_service = DiarizationService()
                return temp_service.is_diarization_available()
            except Exception as e:
                logger.warning(f"Failed to check diarization availability: {e}")
                return False
        else:
            return self._diarization_service.is_diarization_available()

    def get_diarization_requirements(self) -> Dict[str, bool]:
        """Get the status of diarization dependencies."""
        try:
            from .diarization_service import DiarizationService

            temp_service = DiarizationService()
            return temp_service.get_requirements()
        except Exception as e:
            logger.warning(f"Failed to get diarization requirements: {e}")
            return {
                "torch": False,
                "silero_vad": False,
                "speechbrain": False,
                "sklearn": False,
                "torchaudio": False,
            }

    def format_segments_with_timestamps(
        self,
        segments: List[Dict[str, Any]],
        include_timestamps: bool = True,
        include_speakers: bool = True,
    ) -> str:
        """Format segments with optional timestamps and speaker labels."""

        if not segments:
            return ""

        lines = []

        for segment in segments:
            parts = []

            # Add timestamp if requested
            if include_timestamps:
                start = segment.get("start", segment.get("Time_Start", 0))
                end = segment.get("end", segment.get("Time_End", 0))

                # Format timestamps as HH:MM:SS
                start_str = time.strftime("%H:%M:%S", time.gmtime(start))
                end_str = time.strftime("%H:%M:%S", time.gmtime(end))

                parts.append(f"[{start_str} - {end_str}]")

            # Add speaker label if available and requested
            if include_speakers and "speaker_label" in segment:
                parts.append(f"[{segment['speaker_label']}]")
            elif include_speakers and "speaker_id" in segment:
                parts.append(f"[SPEAKER_{segment['speaker_id']}]")

            # Add the text
            text = segment.get("text", segment.get("Text", ""))
            parts.append(text)

            lines.append(" ".join(parts))

        return "\n".join(lines)

    def create_streaming_transcriber(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        source_lang: Optional[str] = None,
        **kwargs,
    ):
        """
        Create a streaming transcriber for real-time STT.
        Currently only supported with parakeet-mlx on macOS.

        Returns:
            StreamingTranscriber object or None if not supported
        """
        provider = provider or self.config["default_provider"]

        if provider == "parakeet-mlx" and PARAKEET_MLX_AVAILABLE:
            logger.info("Creating Parakeet MLX streaming transcriber")

            # Use configured settings or provided parameters
            model = model or self._parakeet_mlx_config["model"]
            precision = kwargs.get("precision", self._parakeet_mlx_config["precision"])
            kwargs.get("attention_type", self._parakeet_mlx_config["attention_type"])

            from ..STT.speech_model_artifacts import SPEECH_STREAM_OPEN

            # The stream claims its model for its own lifetime (released by
            # close() or garbage collection), taken before any load so Backup
            # cannot drop it in between; dropped again if nothing is managed.
            hold = self.hold_speech_model(SPEECH_STREAM_OPEN)
            try:
                with self._parakeet_mlx_model_lock:
                    streaming_model = self._parakeet_mlx_model
                    if (
                        streaming_model is None
                        or getattr(streaming_model, "_model_name", None) != model
                    ):
                        logger.info(
                            f"Loading Parakeet MLX model for streaming: {model}"
                        )
                        try:
                            # Map precision to MLX dtype
                            import mlx.core as mx

                            dtype_map = {
                                "fp32": mx.float32,
                                "fp16": mx.float16,
                                "bf16": mx.bfloat16,
                                "bfloat16": mx.bfloat16,
                                "float32": mx.float32,
                                "float16": mx.float16,
                            }
                            dtype = dtype_map.get(precision, mx.bfloat16)

                            streaming_model = self._load_parakeet_mlx(
                                model,
                                dtype,
                                managed_model_dir=kwargs.get("managed_model_dir"),
                                resolve_managed="managed_model_dir" not in kwargs,
                            )
                            streaming_model._model_name = model
                            logger.info("Model loaded successfully")
                        except Exception as e:
                            hold.release()
                            hold = None
                            logger.error(f"Failed to load model: {str(e)}")
                            return None

                    if self._parakeet_mlx_lease is None:
                        hold.release()
                        hold = None
                # Return a streaming transcriber wrapper
                return ParakeetMLXStreamingTranscriber(
                    streaming_model, source_lang=source_lang or "en", hold=hold
                )
            except BaseException:
                if hold is not None:
                    hold.release()
                raise
        else:
            logger.warning(
                f"Streaming transcription not supported for provider: {provider}"
            )
            return None


class TranscriptionService:
    """Explicit compatibility facade over the retained transcription backend."""

    def __init__(
        self,
        *,
        local_stt_dispatcher: LocalSTTDispatchCoordinator | None = None,
        parakeet_source_service: ParakeetSourceService | None = None,
        local_buffer_owner: ResidentBufferRuntime | None = None,
    ) -> None:
        """Initialize retained/shared execution or an explicit isolated buffer owner.

        The facade closes an injected buffer owner. Shared dispatchers and injected
        source services remain borrowed. Ordinary callers create no buffer owner.
        """

        if local_stt_dispatcher is not None and local_buffer_owner is not None:
            raise ValueError("local STT execution owners are mutually exclusive")
        if local_buffer_owner is not None and not isinstance(
            local_buffer_owner, ResidentBufferRuntime
        ):
            raise TypeError("local_buffer_owner must be a ResidentBufferRuntime")

        self._bridge = LegacyTranscriptionBridge(_LegacyTranscriptionBackend)
        self._local_stt_dispatcher = local_stt_dispatcher
        self._local_buffer_owner = local_buffer_owner
        self._owns_parakeet_source_service = parakeet_source_service is None
        self._parakeet_source_service = (
            parakeet_source_service
            if parakeet_source_service is not None
            else ParakeetSourceService()
        )
        # Preserve construction-time configuration and availability probing.
        _ = self._bridge.config

    @property
    def uses_deferred_local_stt_dispatch(self) -> bool:
        """Return whether Parakeet calls use the app-owned coordinator."""

        return self._local_stt_dispatcher is not None

    @property
    def config(self) -> Dict[str, Any]:
        """Return the retained mutable transcription configuration."""

        return self._bridge.config

    @config.setter
    def config(self, value: Dict[str, Any]) -> None:
        """Replace the retained transcription configuration."""

        self._bridge.config = value

    def cleanup(self) -> None:
        """Clean up resources held by the retained backend."""

        # Failed native cleanup leaves this entire isolated facade in custody
        # until its model process exits; secondary cleanup must not mask it.
        if self._local_buffer_owner is not None:
            self._local_buffer_owner.close()
        try:
            self._bridge.cleanup_legacy()
        finally:
            if self._owns_parakeet_source_service:
                self._parakeet_source_service.close()

    def hold_speech_model(self, label: str) -> object:
        """Claim the resident speech model for a capture until ``release()``.

        Args:
            label: The reason Backup shows while the claim is held.

        Returns:
            The claim (TASK-33621.110.1).
        """
        return self._bridge.hold_speech_model_legacy(label)

    def transcribe(
        self,
        audio_path: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        source_lang: Optional[str] = None,
        target_lang: Optional[str] = None,
        vad_filter: bool = False,
        diarize: bool = False,
        progress_callback: Optional[
            Callable[[float, str, Optional[Dict]], None]
        ] = None,
        batch_route_resolved: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe an audio file through the retained backend.

        Args:
            audio_path: Path to the audio file.
            provider: Optional retained provider identifier.
            model: Optional provider model identifier.
            language: Optional transcription language.
            source_lang: Optional source language for transcription or translation.
            target_lang: Optional translation target language.
            vad_filter: Whether to enable voice activity detection.
            diarize: Whether to enable speaker diarization.
            progress_callback: Optional legacy progress callback.
            batch_route_resolved: Whether batch routing was already resolved.
            **kwargs: Provider-specific options forwarded unchanged.

        Returns:
            The retained backend's transcription dictionary.

        Raises:
            TranscriptionError: If the retained backend cannot transcribe the file.
            ValueError: If a retained provider option is invalid.
        """

        return self._bridge.transcribe_legacy(
            audio_path,
            provider,
            model,
            language,
            source_lang,
            target_lang,
            vad_filter,
            diarize,
            progress_callback,
            batch_route_resolved,
            **kwargs,
        )

    def transcribe_buffer(
        self,
        audio_data: bytes,
        sample_rate: int,
        channels: int = 1,
        sample_width: int = 2,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        language: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Transcribe PCM through shared Parakeet or the retained providers."""

        effective_provider = provider or self.config["default_provider"]
        if effective_provider == "parakeet-onnx":
            buffer_owner = self._local_buffer_owner or self._local_stt_dispatcher
            if buffer_owner is None:
                raise TranscriptionError(
                    "Parakeet ONNX buffer transcription requires the shared local executor."
                )
            source = BufferAudioSource(
                audio_data,
                sample_rate,
                channels,
                sample_width,
            )
            model_id = model or PARAKEET_V2_MODEL
            precision = (
                str(
                    kwargs.pop(
                        "precision",
                        get_cli_setting(
                            "transcription.default_precision",
                            "int8",
                        ),
                    )
                    or "int8"
                )
                .strip()
                .lower()
            )
            dispatch = self._parakeet_source_service.resolve(
                ParakeetSourceKey.from_values(model_id, precision),
                override=kwargs.pop("model_dir", None),
            )
            return buffer_owner.transcribe_buffer(
                source=source,
                dispatch=dispatch,
                language=language or "en",
            )

        return self._bridge.transcribe_buffer_legacy(
            audio_data,
            sample_rate,
            channels,
            sample_width,
            provider,
            model,
            language,
            **kwargs,
        )

    def begin_dictation_capture(
        self,
        *,
        capture_generation: int,
        model: str | None,
        language: str,
        sample_rate: int,
        channels: int,
        sample_width: int,
        on_logical_segment: Callable[[int, str], None],
    ) -> DictationCaptureHandle:
        """Reserve one asynchronous Parakeet dictation capture."""

        if self._local_stt_dispatcher is None:
            raise TranscriptionError("The shared local executor is unavailable.")
        model_id = model or PARAKEET_V2_MODEL
        precision = (
            str(get_cli_setting("transcription.default_precision", "int8") or "int8")
            .strip()
            .lower()
        )
        dispatch = self._parakeet_source_service.resolve(
            ParakeetSourceKey.from_values(model_id, precision),
            override=None,
        )
        return self._local_stt_dispatcher.begin_dictation(
            capture_generation=capture_generation,
            dispatch=dispatch,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            language=language,
            on_logical_segment=on_logical_segment,
        )

    def get_available_providers(self) -> List[str]:
        """Return providers reported by the retained backend."""

        return self._bridge.get_available_providers_legacy()

    def list_available_models(
        self, provider: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """Return models reported by the retained backend."""

        return self._bridge.list_available_models_legacy(provider)

    def get_device_info(self) -> Dict[str, Any]:
        """Return retained backend device information."""

        return self._bridge.get_device_info_legacy()

    def is_diarization_available(self) -> bool:
        """Return retained backend diarization availability."""

        return self._bridge.is_diarization_available_legacy()

    def get_diarization_requirements(self) -> Dict[str, bool]:
        """Return retained backend diarization requirements."""

        return self._bridge.get_diarization_requirements_legacy()

    def format_segments_with_timestamps(
        self,
        segments: List[Dict[str, Any]],
        include_timestamps: bool = True,
        include_speakers: bool = True,
    ) -> str:
        """Format segments through the retained backend."""

        return self._bridge.format_segments_with_timestamps_legacy(
            segments,
            include_timestamps,
            include_speakers,
        )

    def create_streaming_transcriber(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        source_lang: Optional[str] = None,
        **kwargs,
    ):
        """Create a retained-provider streaming transcriber when supported."""

        effective_provider = provider or self.config["default_provider"]
        if effective_provider == "parakeet-onnx":
            return None

        return self._bridge.create_streaming_transcriber_legacy(
            provider,
            model,
            source_lang,
            **kwargs,
        )


class ParakeetMLXStreamingTranscriber:
    """Wrapper for Parakeet MLX streaming transcription."""

    def __init__(self, model, source_lang="en", hold=None):
        self.model = model
        # A managed model's claim, held until close() or garbage collection.
        self._hold_release = (
            None if hold is None else weakref.finalize(self, hold.release)
        )
        if self._hold_release is not None:
            # Never at exit: a daemon stuck on the model lock must not hang it.
            self._hold_release.atexit = False
        self.source_lang = source_lang
        self.audio_buffer = []
        self.sample_rate = 16000  # Parakeet expects 16kHz
        self.context_window = 3.0  # seconds of context to keep

    def add_audio(
        self, audio_chunk: Union["np.ndarray", List[float]], sample_rate: int = 16000
    ):
        """
        Add audio chunk to the buffer and transcribe.

        Args:
            audio_chunk: Audio data as numpy array
            sample_rate: Sample rate of the audio

        Returns:
            Dict with transcription results or None
        """
        # Convert to list if numpy array
        if NUMPY_AVAILABLE and isinstance(audio_chunk, np.ndarray):
            audio_chunk = audio_chunk.tolist()

        # Resample if needed
        if sample_rate != self.sample_rate:
            # Simple resampling - for production use a proper resampling library
            factor = self.sample_rate / sample_rate
            if NUMPY_AVAILABLE:
                indices = np.arange(0, len(audio_chunk), 1 / factor).astype(int)
                indices = indices[indices < len(audio_chunk)]
                audio_chunk = [audio_chunk[i] for i in indices]
            else:
                # Python-only resampling
                resampled = []
                for i in range(int(len(audio_chunk) * self.sample_rate / sample_rate)):
                    src_idx = int(i * sample_rate / self.sample_rate)
                    if src_idx < len(audio_chunk):
                        resampled.append(audio_chunk[src_idx])
                audio_chunk = resampled

        # Add to buffer
        self.audio_buffer.extend(audio_chunk)

        # Keep only context_window seconds
        max_samples = int(self.context_window * self.sample_rate)
        if len(self.audio_buffer) > max_samples:
            self.audio_buffer = self.audio_buffer[-max_samples:]

        # Transcribe if we have enough audio (at least 0.5 seconds)
        min_samples = int(0.5 * self.sample_rate)
        if len(self.audio_buffer) >= min_samples:
            try:
                # Convert buffer to appropriate format
                if NUMPY_AVAILABLE:
                    audio_array = np.array(self.audio_buffer, dtype=np.float32)
                else:
                    # Convert to float list
                    audio_array = [float(x) for x in self.audio_buffer]

                # Transcribe using the model's streaming capability
                # According to the documentation, parakeet-mlx uses transcribe_stream context manager
                # For now, we'll use regular transcribe on the buffer
                result = self.model.transcribe(audio_array)

                # Return formatted result
                return {
                    "text": result.text if hasattr(result, "text") else str(result),
                    "partial": True,
                    "timestamp": time.time(),
                }
            except Exception as e:
                logger.error(f"Streaming transcription error: {str(e)}")
                return None

        return None

    def finalize(self):
        """
        Finalize transcription and return any remaining text.

        Returns:
            Dict with final transcription or None
        """
        if len(self.audio_buffer) > 0:
            try:
                # Convert buffer to appropriate format
                if NUMPY_AVAILABLE:
                    audio_array = np.array(self.audio_buffer, dtype=np.float32)
                else:
                    # Convert to float list
                    audio_array = [float(x) for x in self.audio_buffer]
                result = self.model.transcribe(audio_array)

                text = result.text if hasattr(result, "text") else str(result)
                if text is None:
                    text = ""

                return {"text": text, "partial": False, "timestamp": time.time()}
            except Exception as e:
                logger.error(f"Final transcription error: {str(e)}")
                return None

        return None

    def reset(self):
        """Reset the audio buffer for a new session."""
        self.audio_buffer = []

    def close(self) -> None:
        """End the stream and release its claim on a managed model."""
        if self._hold_release is not None:
            self._hold_release()
