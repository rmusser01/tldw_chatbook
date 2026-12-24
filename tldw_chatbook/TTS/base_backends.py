# base_backends.py
# Description: Separate base classes for API and Local TTS backends
#
# Imports
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, AsyncGenerator, Protocol
from loguru import logger

# Local imports
from tldw_chatbook.TTS.audio_schemas import OpenAISpeechRequest
from tldw_chatbook.Utils.tls_trust import build_httpx_async_client

#######################################################################################################################
#
# Progress Callback Protocol
#


class ProgressCallback(Protocol):
    """Protocol for TTS generation progress callbacks"""

    async def __call__(self, progress_info: Dict[str, Any]) -> None:
        """
        Progress callback with information about generation progress.

        Args:
            progress_info: Dictionary containing progress information:
                - progress: float (0.0-1.0) indicating overall progress
                - processed: int - tokens/samples/characters processed
                - total: int - total tokens/samples/characters to process
                - status: str - human-readable status message
                - eta_seconds: Optional[float] - estimated time remaining
                - current_chunk: Optional[int] - current chunk being processed
                - total_chunks: Optional[int] - total number of chunks
                - metrics: Optional[Dict] - backend-specific metrics
        """
        ...


#
# Base Backend Classes


class TTSBackendBase(ABC):
    """Abstract base class for all TTS backends"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.progress_callback: Optional[ProgressCallback] = None

    @abstractmethod
    async def initialize(self):
        """Async initialization for the backend (e.g., load models)."""
        pass

    @abstractmethod
    async def generate_speech_stream(
        self, request: OpenAISpeechRequest
    ) -> AsyncGenerator[bytes, None]:
        """
        Generates audio for the given text and streams it.
        Should yield bytes of the audio in the request.response_format.
        """
        pass

    @abstractmethod
    async def close(self):
        """Clean up resources."""
        pass

    def get_capabilities(self) -> Dict[str, Any]:
        """Get backend capabilities"""
        return {
            "streaming": True,
            "formats": ["mp3", "wav", "opus", "aac", "flac", "pcm"],
            "voices": [],
            "models": [],
        }

    def set_progress_callback(self, callback: Optional[ProgressCallback]) -> None:
        """
        Set the progress callback for generation tracking.

        Args:
            callback: Progress callback function or None to disable
        """
        self.progress_callback = callback

    async def _report_progress(self, **kwargs) -> None:
        """
        Helper method to report progress if callback is set.

        Args:
            **kwargs: Progress information to pass to callback
        """
        if self.progress_callback:
            try:
                await self.progress_callback(kwargs)
            except Exception as e:
                logger.warning(f"Progress callback error: {e}")


class TTSBackendConnectionError(ValueError):
    """Raised when a TTS backend cannot reach its endpoint.

    A ``ValueError`` subclass on purpose: the backend failure contract is
    "failures are ValueError" and consumers across audiobook, media
    reading, and briefings catch exactly that — the subclass lets the
    events layer distinguish reachability from configuration
    (TASK-15530) without changing any existing consumer.
    """


class TTSRequestRefused(ValueError):
    """A provider's HTTP refusal, with a stable category for callers."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


def http_status_failure(status_code: int, detail: str = "") -> TTSRequestRefused:
    """Describe an HTTP failure without repeating the provider's own text."""
    if status_code == 401:
        category = "authentication_failed"
        message = "Authentication failed. Please check your API configuration"
    elif status_code == 429:
        category = "rate_limited"
        message = "Rate limit exceeded. Please try again later"
    elif status_code >= 500:
        category = "service_unavailable"
        message = "TTS service temporarily unavailable. Please try again later"
    else:
        category = "request_rejected"
        message = "TTS request was rejected by the service"
    suffix = f", {detail}" if detail else ""
    return TTSRequestRefused(category, f"{message} (HTTP {status_code}{suffix}).")


class APITTSBackend(TTSBackendBase):
    """Base class for API-based TTS backends (OpenAI, ElevenLabs, etc.)"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        # Only API backends get HTTP client
        self.client = build_httpx_async_client(timeout=60.0)
        self.api_key: Optional[str] = None
        self.base_url: Optional[str] = None

    async def close(self):
        """Clean up HTTP client"""
        await self.client.aclose()

    def _validate_api_key(self):
        """Validate API key is configured"""
        if not self.api_key:
            logger.error(f"{self.__class__.__name__}: No API key configured")
            raise ValueError("TTS service not configured. Please check your settings.")

    def _get_headers(self) -> Dict[str, str]:
        """Get common HTTP headers"""
        return {
            "Content-Type": "application/json",
        }


class LocalTTSBackend(TTSBackendBase):
    """Base class for local TTS backends (Kokoro, Chatterbox, etc.)"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        # Local backends don't need HTTP client
        self.model_path: Optional[str] = None
        self.device: str = self.config.get("device", "cpu")
        self.model_loaded: bool = False

    async def close(self):
        """Clean up model resources"""
        # Override in subclasses to unload models
        self.model_loaded = False

    def _validate_model_loaded(self):
        """Validate model is loaded"""
        if not self.model_loaded:
            logger.error(f"{self.__class__.__name__}: Model not loaded")
            raise RuntimeError("TTS model not loaded. Please check your configuration.")

    @abstractmethod
    async def load_model(self):
        """Load the TTS model into memory"""
        pass


class StreamingTTSMixin:
    """Mixin for streaming audio generation"""

    async def stream_with_chunks(
        self, audio_generator: AsyncGenerator[bytes, None], chunk_size: int = 8192
    ) -> AsyncGenerator[bytes, None]:
        """
        Helper to ensure consistent chunk sizes for streaming.

        Args:
            audio_generator: Source audio generator
            chunk_size: Target chunk size in bytes

        Yields:
            Audio chunks of consistent size (except last chunk)
        """
        buffer = bytearray()

        async for chunk in audio_generator:
            buffer.extend(chunk)

            # Yield complete chunks
            while len(buffer) >= chunk_size:
                yield bytes(buffer[:chunk_size])
                buffer = buffer[chunk_size:]

        # Yield remaining data
        if buffer:
            yield bytes(buffer)


#
# End of base_backends.py
#######################################################################################################################
