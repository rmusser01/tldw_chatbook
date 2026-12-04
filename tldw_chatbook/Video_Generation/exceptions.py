"""Exceptions for video generation adapters."""

from threading import Event
from typing import Literal

RemoteCancelOutcome = Literal[
    "not_submitted", "cancelled", "refused", "deleted", "unconfirmed"
]
"""What happened to the submitted work when the user pressed Stop (TASK-33621.50).

``not_submitted``: stopped before submission. ``cancelled``: the vendor confirmed it cancelled the task, so it is not
billed. ``refused``: the vendor refused cancellation in the current status;
remote state and billing remain uncertain. ``deleted``: a completed or failed
task's record was deleted; this implies neither a successful clip nor a certain
charge. ``unconfirmed``: the cancel request failed or its answer was not
recognized, so the task may still run and be billed.
"""


class VideoGenerationError(RuntimeError):
    """Raised when video generation fails."""

    def __init__(self, message: str = "video generation failed") -> None:
        super().__init__(message)


class VideoBackendUnavailableError(VideoGenerationError):
    """Raised when a video backend is not configured or available."""

    def __init__(self, message: str = "video backend unavailable") -> None:
        super().__init__(message)


class VideoGenerationCancelled(VideoGenerationError):
    """Raised when a generation stops because the caller cancelled it.

    A stop, not a failure (TASK-33621.45): callers report it as stopped.

    Attributes:
        remote_cancel: The provider outcome, or ``not_submitted`` before dispatch.
    """

    def __init__(
        self,
        message: str = "video generation cancelled by user",
        *,
        remote_cancel: RemoteCancelOutcome | None = None,
    ) -> None:
        super().__init__(message)
        self.remote_cancel = remote_cancel


def raise_if_cancelled_before_submit(cancel_event: Event | None) -> None:
    """Prevent a stopped request from creating a provider job."""
    if cancel_event is not None and cancel_event.is_set():
        raise VideoGenerationCancelled("Video generation stopped before anything was sent", remote_cancel="not_submitted")
