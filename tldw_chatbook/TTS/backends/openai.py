# openai.py
# Description: OpenAI TTS API backend implementation
#
# Imports
from typing import AsyncGenerator, Optional, Dict, Any
from uuid import uuid4
import httpx
from loguru import logger

# Local imports
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.TTS.audio_limits import check_buffered_audio_size
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.base_backends import (
    APITTSBackend,
    TTSBackendConnectionError,
)
from tldw_chatbook.TTS.legacy_catalogs import LEGACY_MODELS, OPENAI_VOICES
from tldw_chatbook.TTS.openai_compatible_config import (
    OpenAIAuthenticationMode,
    is_openai_speech_shutdown,
    normalize_openai_authentication_mode,
    normalize_openai_compatible_endpoint,
    openai_speech_shutdown_notice,
)
from tldw_chatbook.TTS.pocket_tts_native import (
    POCKET_TTS_WAV_ONLY_COPY,
    is_pocket_tts_native_url,
    pocket_tts_form,
    repair_streamed_wav,
)
from tldw_chatbook.config import (
    DEFAULT_APP_TTS_CONFIG,
    get_api_key,
    get_cli_setting,
    resolve_provider_api_key,
)

#: Template values of ``[app_tts] OPENAI_API_KEY_fallback`` that
#: ``resolve_provider_api_key`` would accept as keys (TASK-34100.43): the
#: app's own default and the 2025-07 template's example.
APP_TTS_FALLBACK_PLACEHOLDERS = frozenset(
    {DEFAULT_APP_TTS_CONFIG["OPENAI_API_KEY_fallback"], "sk-your-api-key"}
)

#######################################################################################################################
#
# OpenAI TTS Backend Implementation


_DEFAULT_OPENAI_TTS_URL = "https://api.openai.com/v1/audio/speech"


def _http_status_failure(status_code: int) -> tuple[str, ValueError]:
    if status_code == 401:
        return (
            "authentication_failed",
            ValueError(
                "Authentication failed. Please check your API configuration (HTTP 401)."
            ),
        )
    if status_code == 429:
        return (
            "rate_limited",
            ValueError("Rate limit exceeded. Please try again later (HTTP 429)."),
        )
    if status_code >= 500:
        return (
            "service_unavailable",
            ValueError(
                "TTS service temporarily unavailable. Please try again later "
                f"(HTTP {status_code})."
            ),
        )
    return (
        "request_rejected",
        ValueError(f"TTS request was rejected by the service (HTTP {status_code})."),
    )


class OpenAITTSBackend(APITTSBackend):
    """OpenAI Text-to-Speech API backend"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        supplied_config = config or {}
        endpoint = normalize_openai_compatible_endpoint(
            supplied_config.get("OPENAI_BASE_URL", _DEFAULT_OPENAI_TTS_URL)
        )
        authentication_mode = normalize_openai_authentication_mode(
            supplied_config.get("OPENAI_AUTH_MODE"),
            endpoint=endpoint,
        )
        organization_id = str(supplied_config.get("OPENAI_ORG_ID") or "").strip()
        if "\r" in organization_id or "\n" in organization_id:
            raise ValueError("OpenAI organization ID cannot contain line breaks")

        super().__init__(config)

        self.authentication_mode = authentication_mode
        self.api_key = None
        if authentication_mode is OpenAIAuthenticationMode.API_KEY:
            # TASK-32894. This used to hand-roll its own five-branch lookup
            # with `os.getenv("OPENAI_API_KEY")` FIRST, inverting ADR-012's
            # 2026-09-19 amendment (a stored `api_settings.openai.api_key`
            # outranks the env var it names), and screened no branch -- so
            # the shipped `<API_KEY_HERE>` placeholder and a padded key both
            # reached the wire. `config.get_api_key` is the shared accessor
            # that implements the ruling, and it runs every source through
            # `resolve_provider_api_key`. Order here: the caller's explicit
            # per-instance config, then the shared resolver
            # (api_settings > env > legacy `[API]` > conventional env), then
            # the TTS-only `app_tts` fallback.
            self.api_key = resolve_provider_api_key(
                self.config.get("OPENAI_API_KEY")
            ) or get_api_key("openai")
            if not self.api_key:
                # TASK-34100.43: one key, not the section. get_cli_setting
                # ("app_tts") has no key and returned None, so this fallback
                # was dead from 60757e8af2 (2025-07-19) on. Its template
                # values pass resolve_provider_api_key, so screen them here.
                fallback = resolve_provider_api_key(
                    get_cli_setting("app_tts", "OPENAI_API_KEY_fallback")
                )
                if fallback not in APP_TTS_FALLBACK_PLACEHOLDERS:
                    self.api_key = fallback
            logger.debug(
                "OpenAITTSBackend: API key resolved: "
                f"{'found' if self.api_key else 'not found'}"
            )

        self.endpoint = endpoint
        self.base_url = endpoint.speech_url
        self.organization_id = organization_id or None
        # OpenAI-compatible servers (e.g. pocket-tts) define their own models and
        # voices and are typically keyless, so OpenAI-specific constraints only
        # apply when talking to the official endpoint.
        self.is_custom_endpoint = not endpoint.official
        # TASK-34100.8: pocket-tts's own server speaks POST /tts (form fields,
        # streamed WAV), not the OpenAI route; an exact /tts path selects it.
        self.pocket_tts_native = is_pocket_tts_native_url(self.base_url)

        if not self.api_key and authentication_mode is OpenAIAuthenticationMode.API_KEY:
            logger.warning("OpenAITTSBackend: No API key configured")

    async def initialize(self):
        """Initialize the backend"""
        logger.info("OpenAITTSBackend initialized")
        if (
            not self.api_key
            and self.authentication_mode is OpenAIAuthenticationMode.API_KEY
        ):
            logger.warning(
                "OpenAITTSBackend: No API key available. Requests will fail."
            )

    async def generate_speech_stream(
        self, request: OpenAISpeechRequest
    ) -> AsyncGenerator[bytes, None]:
        """
        Generate speech using OpenAI's API and stream the response.

        Args:
            request: OpenAI speech request parameters

        Yields:
            Audio bytes in the requested format
        """
        if self.authentication_mode is OpenAIAuthenticationMode.API_KEY:
            self._validate_api_key()

        # Validate input text
        if not request.input:
            raise ValueError("Text input is required.")

        # Input length validation (OpenAI has a 4096 character limit)
        if len(request.input) > 4096:
            raise ValueError("Text input exceeds maximum length of 4096 characters.")

        headers = {"Content-Type": "application/json"}
        if (
            self.authentication_mode is OpenAIAuthenticationMode.API_KEY
            and self.api_key
        ):
            headers["Authorization"] = f"Bearer {self.api_key}"
        # The org ID is OpenAI account metadata — never forward it to
        # third-party OpenAI-compatible servers.
        if self.organization_id and not self.is_custom_endpoint:
            headers["OpenAI-Organization"] = self.organization_id

        model = request.model

        # Only the voices of tts-1 and tts-1-hd are known; custom endpoints and
        # other models define their own.
        if (
            self.is_custom_endpoint
            or model not in LEGACY_MODELS["openai"]
            or request.voice in OPENAI_VOICES
        ):
            voice = request.voice
        else:
            logger.warning(f"Invalid voice '{request.voice}', defaulting to 'alloy'")
            voice = "alloy"

        # Validate response format
        valid_formats = ["mp3", "opus", "aac", "flac", "wav", "pcm"]
        if request.response_format not in valid_formats:
            logger.warning(
                f"Invalid format '{request.response_format}', defaulting to 'mp3'"
            )
            response_format = "mp3"
        else:
            response_format = request.response_format

        if self.pocket_tts_native and response_format != "wav":
            raise ValueError(POCKET_TTS_WAV_ONLY_COPY)

        # Validate speed (0.25 to 4.0)
        speed = max(0.25, min(4.0, request.speed))
        if speed != request.speed:
            logger.warning(f"Speed {request.speed} clamped to {speed}")

        payload = {
            "model": model,
            "input": request.input,
            "voice": voice,
            "response_format": response_format,
            "speed": speed,
        }

        logger.info(
            f"OpenAITTSBackend: Requesting TTS for {len(request.input)} characters"
        )
        logger.debug(
            f"OpenAITTSBackend: Request params: model={model}, voice={voice}, "
            f"format={response_format}, speed={speed}"
        )

        if self.pocket_tts_native:
            headers.pop("Content-Type")
            body_kwargs: Dict[str, Any] = {
                "data": pocket_tts_form(request.input, voice)
            }
        else:
            body_kwargs = {"json": payload}
        native_body = bytearray()
        safe_failure: Exception | None = None
        try:
            async with self.client.stream(
                "POST", self.base_url, headers=headers, **body_kwargs
            ) as response:
                response.raise_for_status()

                # Report that we're receiving data
                await self._report_progress(
                    progress=0.1,
                    processed=0,
                    total=len(request.input),
                    status="Receiving audio from OpenAI",
                )

                # Stream the audio data
                chunk_size = 1024 if response_format == "pcm" else 8192
                total_bytes = 0
                chunk_count = 0

                async for chunk in response.aiter_bytes(chunk_size=chunk_size):
                    if self.pocket_tts_native:
                        # The streamed header's sizes are placeholders; hold
                        # the body so they can be repaired below -- within
                        # the shared buffered-audio limit (review round 1,
                        # F14: a long reply is minutes of 24 kHz WAV).
                        check_buffered_audio_size(len(native_body) + len(chunk))
                        native_body.extend(chunk)
                    else:
                        yield chunk
                    total_bytes += len(chunk)
                    chunk_count += 1

                    # Update progress periodically
                    if chunk_count % 10 == 0:
                        # Estimate progress based on typical audio size
                        estimated_progress = min(
                            0.9, total_bytes / (len(request.input) * 100)
                        )
                        await self._report_progress(
                            progress=estimated_progress,
                            processed=total_bytes,
                            total=total_bytes,
                            status=f"Streaming audio: {total_bytes / 1024:.1f} KB",
                            metrics={"chunks": chunk_count},
                        )

                if not total_bytes:
                    raise ValueError("TTS service returned no audio.")
                if self.pocket_tts_native:
                    yield repair_streamed_wav(bytes(native_body))

                # Report completion
                await self._report_progress(
                    progress=1.0,
                    processed=total_bytes,
                    total=total_bytes,
                    status=f"Completed: {total_bytes / 1024:.1f} KB of {response_format} audio",
                    metrics={"total_bytes": total_bytes, "chunks": chunk_count},
                )

            logger.info("OpenAITTSBackend: Successfully completed TTS generation")

        except TTSOperationError:
            raise

        except httpx.HTTPStatusError as error:
            status_code = error.response.status_code
            category, safe_failure = _http_status_failure(status_code)
            if not self.is_custom_endpoint and is_openai_speech_shutdown(
                model, status_code
            ):
                category = "model_ended"
                safe_failure = TTSOperationError(
                    code="model_invalid",
                    message=f"{openai_speech_shutdown_notice()} Choose another "
                    "provider or voice profile, or point OpenAI at a compatible "
                    "server in Settings ▸ Speech & TTS.",
                    retryable=False,
                    operation_id=uuid4().hex,
                    recovery_action="leave_openai_speech",
                )
            logger.error(
                "OpenAITTSBackend: Request failed "
                f"(http_status={status_code}, category={category})"
            )

        except httpx.RequestError:
            # Log without exposing connection details
            logger.error("OpenAITTSBackend: Network request failed")
            safe_failure = TTSBackendConnectionError(
                "Unable to connect to TTS service. Please check your internet connection."
            )

        except Exception:
            # Log error without stack trace that might contain sensitive data
            logger.error("OpenAITTSBackend: Unexpected error during TTS generation")
            safe_failure = ValueError(
                "An unexpected error occurred during TTS generation."
            )

        if safe_failure is not None:
            raise safe_failure


#
# End of openai.py
#######################################################################################################################
