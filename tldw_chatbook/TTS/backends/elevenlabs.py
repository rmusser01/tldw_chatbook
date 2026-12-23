# elevenlabs.py
# Description: ElevenLabs TTS API backend implementation
#
# Imports
import re
from typing import AsyncGenerator, Optional, Dict, Any
import httpx
from loguru import logger

# Local imports
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.TTS.adapter_types import TTSOperationError
from tldw_chatbook.TTS.audio_limits import check_buffered_audio_size
from tldw_chatbook.TTS.base_backends import APITTSBackend, http_status_failure
from tldw_chatbook.config import (
    get_api_key,
    get_cli_setting,
    resolve_provider_api_key,
)

#######################################################################################################################
#
# ElevenLabs TTS Backend Implementation


def voice_settings(config) -> dict[str, float | bool]:
    """Resolve the four nonsecret controls sent in the ElevenLabs voice payload."""

    def setting(key, default):
        return (
            config[key] if key in config else get_cli_setting("app_tts", key, default)
        )

    return {
        "stability": float(setting("ELEVENLABS_VOICE_STABILITY", "0.5")),
        "similarity_boost": float(setting("ELEVENLABS_SIMILARITY_BOOST", "0.8")),
        "style": float(setting("ELEVENLABS_STYLE", "0.0")),
        "use_speaker_boost": str(
            setting("ELEVENLABS_USE_SPEAKER_BOOST", "true")
        ).lower()
        == "true",
    }


async def _refusal_code(response: httpx.Response) -> str:
    """Return ElevenLabs' short code, such as voice_not_found, never its free text."""
    try:
        await response.aread()
        code = response.json()["detail"]["status"]
        return code if re.fullmatch(r"[a-z_]{1,64}", code) else ""
    except Exception:
        return ""


class ElevenLabsTTSBackend(APITTSBackend):
    """ElevenLabs Text-to-Speech API backend"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)

        # TASK-32894: route the credential through the shared accessor
        # rather than hand-rolling the lookup. The old chain never consulted
        # `api_settings.elevenlabs.api_key` at all -- a key saved through
        # Settings was invisible to this backend -- and screened nothing, so
        # a placeholder or a padded value went out as a credential.
        # `config.get_api_key` implements ADR-012's 2026-09-19 precedence
        # (stored key > env var > legacy `[API]`) and runs every source
        # through `resolve_provider_api_key`.
        self.api_key = resolve_provider_api_key(
            self.config.get("ELEVENLABS_API_KEY")
        ) or get_api_key("elevenlabs")
        if not self.api_key:
            # TTS-only fallback, below every provider-credential source.
            self.api_key = resolve_provider_api_key(
                get_cli_setting("app_tts", "ELEVENLABS_API_KEY_fallback")
            )

        # Get voice settings from config
        self.default_voice = self.config.get(
            "ELEVENLABS_DEFAULT_VOICE",
            get_cli_setting(
                "app_tts", "ELEVENLABS_DEFAULT_VOICE", "21m00Tcm4TlvDq8ikWAM"
            ),
        )
        self.default_model = self.config.get(
            "ELEVENLABS_DEFAULT_MODEL",
            get_cli_setting(
                "app_tts", "ELEVENLABS_DEFAULT_MODEL", "eleven_multilingual_v2"
            ),
        )
        self.output_format = self.config.get(
            "ELEVENLABS_OUTPUT_FORMAT",
            get_cli_setting("app_tts", "ELEVENLABS_OUTPUT_FORMAT", "mp3_44100_192"),
        )

        settings = voice_settings(self.config)
        self.voice_stability = settings["stability"]
        self.similarity_boost = settings["similarity_boost"]
        self.style = settings["style"]
        self.use_speaker_boost = settings["use_speaker_boost"]

        self.base_url = "https://api.elevenlabs.io/v1"

        if not self.api_key:
            logger.warning("ElevenLabsTTSBackend: No API key configured")

    async def initialize(self):
        """Initialize the backend"""
        logger.info("ElevenLabsTTSBackend initialized")
        if not self.api_key:
            logger.warning(
                "ElevenLabsTTSBackend: No API key available. Requests will fail."
            )

    async def generate_speech_stream(
        self, request: OpenAISpeechRequest
    ) -> AsyncGenerator[bytes, None]:
        """
        Generate speech using ElevenLabs API and stream the response.

        Args:
            request: Speech request parameters

        Yields:
            Audio bytes in the requested format
        """
        # Use base class method to validate API key
        self._validate_api_key()

        # Validate input text
        if not request.input:
            raise ValueError("Text input is required.")

        # Input length validation (ElevenLabs has a 5000 character limit per request)
        if len(request.input) > 5000:
            raise ValueError("Text input exceeds maximum length of 5000 characters.")

        # Map voice to ElevenLabs voice ID
        voice_id = get_elevenlabs_voice_id(request.voice)
        if voice_id == request.voice and len(voice_id) < 15:
            # Not a valid voice ID, use default
            voice_id = self.default_voice
            logger.warning(
                f"Voice '{request.voice}' not recognized, using default voice ID"
            )

        # Map OpenAI format to ElevenLabs format if needed
        output_format = self._map_output_format(request.response_format)

        # Construct URL with output format parameter
        url = f"{self.base_url}/text-to-speech/{voice_id}/stream?output_format={output_format}"

        headers = {
            "Accept": "application/json",
            "xi-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        # Map model names if needed
        model_id = request.model
        if model_id in ["tts-1", "tts-1-hd", "kokoro"]:
            # Use default ElevenLabs model for non-ElevenLabs models
            model_id = self.default_model

        # Use default voice settings
        voice_settings = {
            "stability": self.voice_stability,
            "similarity_boost": self.similarity_boost,
            "style": self.style,
            "use_speaker_boost": self.use_speaker_boost,
        }

        # Override with request-specific settings if provided
        if hasattr(request, "extra_params") and request.extra_params:
            if "stability" in request.extra_params:
                voice_settings["stability"] = float(request.extra_params["stability"])
            if "similarity_boost" in request.extra_params:
                voice_settings["similarity_boost"] = float(
                    request.extra_params["similarity_boost"]
                )
            if "style" in request.extra_params:
                voice_settings["style"] = float(request.extra_params["style"])
            if "use_speaker_boost" in request.extra_params:
                voice_settings["use_speaker_boost"] = bool(
                    request.extra_params["use_speaker_boost"]
                )

        payload = {
            "text": request.input,
            "model_id": model_id,
            "output_format": output_format,
            "voice_settings": voice_settings,
        }

        # Add optional parameters
        if hasattr(request, "seed") and request.seed is not None:
            payload["seed"] = request.seed

        logger.info(
            f"ElevenLabsTTSBackend: Requesting TTS for {len(request.input)} characters"
        )
        logger.debug(
            f"ElevenLabsTTSBackend: Request params: model={model_id}, voice={voice_id}, "
            f"format={output_format}, stability={voice_settings['stability']}, "
            f"similarity={voice_settings['similarity_boost']}, style={voice_settings['style']}, "
            f"speaker_boost={voice_settings['use_speaker_boost']}"
        )

        refusal = ""
        try:
            async with self.client.stream(
                "POST", url, headers=headers, json=payload
            ) as response:
                if response.is_error:
                    # The body can only be read while the stream is open.
                    refusal = await _refusal_code(response)
                response.raise_for_status()

                # Stream the audio data
                chunk_size = 1024
                converted_format = request.response_format in {"wav", "aac", "flac"}
                buffered = bytearray()
                received_bytes = 0
                async for chunk in response.aiter_bytes(chunk_size=chunk_size):
                    received_bytes += len(chunk)
                    if converted_format:
                        check_buffered_audio_size(len(buffered) + len(chunk))
                        buffered.extend(chunk)
                    else:
                        yield chunk

                if not received_bytes:
                    raise ValueError("TTS service returned no audio.")

                if converted_format:
                    from tldw_chatbook.TTS.audio_service import get_audio_service

                    if not buffered or len(buffered) % 2:
                        raise ValueError("ElevenLabs returned invalid PCM audio.")
                    yield await get_audio_service().convert_audio(
                        bytes(buffered),
                        request.response_format,
                        source_format="pcm",
                        sample_rate=24000,
                    )

            logger.info("ElevenLabsTTSBackend: Successfully completed TTS generation")

        except TTSOperationError:
            raise

        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            safe_failure = http_status_failure(status, refusal)
            logger.error(
                "ElevenLabs request failed (status={}, category={})",
                status,
                safe_failure.category,
            )
        except httpx.RequestError:
            logger.error("ElevenLabs network request failed")
            safe_failure = ValueError(
                "Unable to connect to TTS service. Please check your internet connection."
            )
        except Exception as error:
            logger.error(
                "ElevenLabs audio generation failed type={}", type(error).__name__
            )
            safe_failure = ValueError(
                "An unexpected error occurred during TTS generation."
            )
        else:
            return
        raise safe_failure

    def _map_output_format(self, format: str) -> str:
        """Map common format names to ElevenLabs format strings"""
        # Simple format to ElevenLabs format mapping
        simple_format_map = {
            "mp3": "mp3_44100_192",  # High quality MP3
            "opus": "opus_48000_128",
            "aac": "pcm_24000",
            "flac": "pcm_24000",
            "wav": "pcm_24000",  # Wrap one complete PCM response locally.
            "pcm": "pcm_24000",
        }

        # If format is already an ElevenLabs format string, validate it
        if "_" in format:  # e.g., "mp3_44100_192"
            valid_elevenlabs_formats = [
                "mp3_44100_32",
                "mp3_44100_64",
                "mp3_44100_96",
                "mp3_44100_128",
                "mp3_44100_192",
                "pcm_16000",
                "pcm_22050",
                "pcm_24000",
                "pcm_44100",
                "ulaw_8000",
            ]
            if format in valid_elevenlabs_formats:
                return format
            else:
                logger.warning(f"Invalid ElevenLabs format '{format}', using default")
                return self.output_format

        # Map simple format or use default
        return simple_format_map.get(format.lower(), self.output_format)


# Voice ID mapping for common names
ELEVENLABS_VOICE_MAP = {
    # Map OpenAI-style names to ElevenLabs voice IDs (these are examples)
    "rachel": "21m00Tcm4TlvDq8ikWAM",
    "domi": "AZnzlk1XvdvUeBnXmlld",
    "bella": "EXAVITQu4vr4xnSDxMaL",
    "antoni": "ErXwobaYiN019PkySvjV",
    "elli": "MF3mGyEYCl7XYWbV9V6O",
    "josh": "TxGEqnHWrfWFTfGW9XjX",
    "arnold": "VR6AewLTigWG4xSOukaG",
    "adam": "pNInz6obpgDQGcFmaJgB",
    "sam": "yoZ06aMxZJJ28mfd3POQ",
}


def get_elevenlabs_voice_id(name: str) -> str:
    """Get ElevenLabs voice ID from a friendly name or return as-is if already an ID"""
    # If it looks like a voice ID (long string), return as-is
    if len(name) > 15:
        return name

    # Otherwise try to map from friendly name
    return ELEVENLABS_VOICE_MAP.get(name.lower(), name)


#
# End of elevenlabs.py
#######################################################################################################################
