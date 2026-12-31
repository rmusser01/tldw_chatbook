"""The two ways a shared voice detector keeps an install from finishing."""

from __future__ import annotations

from tldw_chatbook.Local_Ingestion.parakeet_v2_artifact import parakeet_vad_reference
from tldw_chatbook.Model_Artifacts.acquisition import (
    TransferError,
    TransferFailureCode,
)
from tldw_chatbook.Model_Artifacts.service import ArtifactUnreadableError


def detector_unreadable() -> TransferError:
    """What a plan raises when another program has the detector's file open."""
    error = TransferError(
        "silero-vad could not be read",
        retryable=True,
        code=TransferFailureCode.LOCAL_STATE,
    )
    error.__cause__ = ArtifactUnreadableError("installed files could not be read")
    return error


def detector_in_use() -> TransferError:
    """What an install raises while dictation holds the detector."""
    return TransferError(
        "silero-vad is in use",
        retryable=True,
        code=TransferFailureCode.LOCAL_STATE,
        in_use_ref=parakeet_vad_reference(),
    )
