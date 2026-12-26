"""Exceptions for image generation adapters."""

from ipaddress import ip_address
from typing import Any, Literal
from urllib.parse import urlparse


_LOCAL_IMAGE_GEN_BACKENDS = frozenset(
    {
        "swarmui",
        "comfyui",
        "stable_diffusion_cpp",
    }
)
_CONNECTION_ERROR_CLASS_NAMES = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "ConnectionRefusedError",
        "RemoteProtocolError",
    }
)
_CONNECTION_ERROR_MARKERS = (
    "connection refused",
    "[errno 61]",
    "[errno 111]",
    "all connection attempts failed",
    "failed to establish a new connection",
    "name or service not known",
    "nodename nor servname provided",
)


def _is_loopback_url(url: str) -> bool:
    """Return True when ``url`` targets localhost or a loopback IP address."""
    if not url:
        return False
    parsed = urlparse(url if "://" in url else f"http://{url}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _display_origin(url: str) -> str:
    """Format ``url`` as ``scheme://hostname[:port]`` without userinfo, path, query, or fragment."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip()
    if not host:
        return ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    scheme = (parsed.scheme or "http").lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    return f"{scheme}://{host}:{port}" if port is not None else f"{scheme}://{host}"


def _is_local_backend(backend: str, url: str) -> bool:
    return backend.strip().lower() in _LOCAL_IMAGE_GEN_BACKENDS or _is_loopback_url(url)


def _is_connection_error(error: Exception | str) -> bool:
    """Return True when ``error`` represents a transport/socket reachability failure."""
    seen: set[int] = set()
    current: Any = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (ConnectionRefusedError, ConnectionError)):
            return True
        if isinstance(current, BaseException) and (
            type(current).__name__ in _CONNECTION_ERROR_CLASS_NAMES
        ):
            return True
        text = str(current).lower()
        if any(marker in text for marker in _CONNECTION_ERROR_MARKERS):
            return True
        if isinstance(current, BaseException):
            current = current.__cause__ or current.__context__
        else:
            break
    return False


def _configured_backend_url(backend: str, cfg: Any = None) -> str:
    """Best-effort lookup of ``backend``'s configured base URL without raising."""
    try:
        from tldw_chatbook.Image_Generation.config import (  # noqa: PLC0415
            _NON_SECRET,
            get_image_generation_config,
        )

        flat_field = _NON_SECRET.get((backend, "base_url"))
        if not flat_field:
            return ""
        resolved_cfg = cfg if cfg is not None else get_image_generation_config()
        value = getattr(resolved_cfg, flat_field, None)
        return str(value).strip() if value else ""
    except Exception:
        return ""


def friendly_image_generation_error(
    backend: str, error: Exception | str, *, cfg: Any = None
) -> str | None:
    """Translate raw socket/connection errors into actionable Settings guidance.

    Returns ``None`` when ``error`` is not a connectivity failure so callers
    keep their existing error message verbatim.
    """
    if not _is_connection_error(error):
        return None
    backend_name = (backend or "the image backend").strip()
    url = _configured_backend_url(backend_name, cfg=cfg)
    display_url = _display_origin(url)
    guidance = (
        "Start the local server or pick another backend in Settings ▸ Image Generation (F4)."
        if _is_local_backend(backend_name, url)
        else "Check your network connection and backend URL, or pick another backend in Settings ▸ Image Generation (F4)."
    )
    if display_url:
        return f"Could not reach {backend_name} at {display_url}. {guidance}"
    return f"Could not reach {backend_name}. {guidance}"


ComfyUIImageEditPhase = Literal[
    "request_validation",
    "packaged_workflow_validation",
    "remote_schema_preflight",
    "source_upload",
    "prompt_submission",
    "history_polling",
    "output_descriptor_validation",
    "output_download",
    "persistence",
]

_COMFYUI_IMAGE_EDIT_GUIDANCE: dict[ComfyUIImageEditPhase, str] = {
    "request_validation": "The image-edit request is invalid. Check the source image and controls.",
    "packaged_workflow_validation": "The packaged image-edit workflow is unavailable.",
    "remote_schema_preflight": "The image-edit server is not compatible with this workflow.",
    "source_upload": "The source image could not be uploaded. Please try again.",
    "prompt_submission": "The image-edit request could not be submitted. Please try again.",
    "history_polling": "The image-edit operation did not complete. Please try again.",
    "output_descriptor_validation": "The image-edit server returned an invalid output.",
    "output_download": "The edited image could not be downloaded safely.",
    "persistence": "The edited image could not be saved locally. The source remains staged.",
}


class ImageGenerationError(RuntimeError):
    """Raised when image generation fails."""

    def __init__(self, message: str = "image generation failed") -> None:
        super().__init__(message)


class ImageBackendUnavailableError(ImageGenerationError):
    """Raised when an image backend is not configured or available."""

    def __init__(self, message: str = "image backend unavailable") -> None:
        super().__init__(message)


class ImageGenerationCancelled(ImageGenerationError):
    """Raised when image generation observes caller cancellation."""

    def __init__(self, message: str = "image generation cancelled") -> None:
        super().__init__(message)


class ComfyUIImageEditError(ImageGenerationError):
    """Privacy-safe image-edit failure carrying a closed operation phase."""

    def __init__(self, phase: ComfyUIImageEditPhase) -> None:
        guidance = _COMFYUI_IMAGE_EDIT_GUIDANCE.get(phase)
        if guidance is None:
            raise ValueError("unknown image-edit failure phase")
        self.phase = phase
        super().__init__(guidance)
