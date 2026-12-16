"""Validate the loop's final update against its protected continuation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tldw_chatbook.Provider_Contract.provider_continuation import (
        ProviderContinuationCheckpoint,
    )


def valid_final_update(
    current: ProviderContinuationCheckpoint,
    candidate: ProviderContinuationCheckpoint,
    assistant_content: str,
) -> bool:
    from .agent_runtime import (
        _same_continuation_target,
        moonshot_model_returns_reasoning_content,
    )

    if (
        candidate.state != "complete"
        or not _same_continuation_target(current, candidate)
        or candidate.checkpoint_revision != current.checkpoint_revision + 1
    ):
        return False
    if current.schema_version == 4:
        return (
            candidate.rounds[:-1] == current.rounds
            and not candidate.rounds[-1].calls
            and candidate.rounds[-1].assistant_content == assistant_content
        )
    if current.provider == "moonshot" and moonshot_model_returns_reasoning_content(
        current.model
    ):
        final_round = candidate.rounds[-1]
        if not final_round.calls:
            return (
                candidate.rounds[:-1] == current.rounds
                and final_round.assistant_content == assistant_content
            )
        # Reasoning-absent family completion keeps the pre-19170 durable
        # shape (rounds unchanged). kimi-k3 cannot reach this arm through
        # canonical parse -- its complete checkpoints must end with the
        # final reasoning round (TASK-19170).
        return candidate.rounds == current.rounds
    return candidate.rounds == current.rounds
