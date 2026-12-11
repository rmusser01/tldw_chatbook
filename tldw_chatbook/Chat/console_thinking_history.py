"""Provider-specific replay of optional displayable Console thinking history."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from tldw_chatbook.Provider_Contract.thinking_blocks import (
    SUPPORTED_THINKING_ENVELOPE_VERSIONS,
    DisplayableThinkingBlock,
    ThinkingEnvelope,
    ThinkingHistoryPolicy,
    normalize_thinking_history_policy,
)

from .local_reasoning import ReasoningReplayPolicy, supports_local_reasoning

EffectiveThinkingHistoryPolicy = Literal["auto", "include", "exclude", "required"]
ThinkingReplayDisposition = Literal["displayable", "proprietary", "ignored"]
_START_ANCHORED_FORMAT = "start_anchored_think"
_SERIALIZATION_ERROR = "Thinking history could not be serialized safely."


class ThinkingHistorySerializationError(ValueError):
    """Reject strict replay without exposing stored thinking text."""


@dataclass(frozen=True, slots=True)
class ProviderThinkingSidecar:
    """One supported thinking envelope attached to its exact assistant owner."""

    owner_message_id: str
    envelope: ThinkingEnvelope = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.owner_message_id) is not str or not self.owner_message_id.strip():
            raise ValueError("Thinking owner ID must be nonblank.")
        if not isinstance(self.envelope, ThinkingEnvelope):
            raise TypeError("Thinking envelope must be canonical.")


@dataclass(frozen=True, slots=True)
class ResolvedThinkingBlock:
    """One complete block approved for this exact target serializer."""

    owner_message_id: str
    source_format: str
    text: str = field(repr=False)


@dataclass(frozen=True, slots=True)
class ThinkingOwnerGroup:
    """Optional replay blocks retained or evicted with their visible owner."""

    owner_message_id: str
    blocks: tuple[ResolvedThinkingBlock, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if type(self.owner_message_id) is not str or not self.owner_message_id.strip():
            raise ValueError("Thinking owner ID must be nonblank.")
        blocks = tuple(self.blocks)
        if not blocks or any(
            not isinstance(block, ResolvedThinkingBlock)
            or block.owner_message_id != self.owner_message_id
            for block in blocks
        ):
            raise ValueError("Thinking blocks must match one nonempty owner group.")
        object.__setattr__(self, "blocks", blocks)


@dataclass(frozen=True, slots=True)
class ThinkingReplayTarget:
    """Frozen adapter facts that decide optional replay compatibility."""

    provider: str
    model: str
    protocol: str
    disposition: ThinkingReplayDisposition
    round_trip_version: int | None
    reasoning_replay: ReasoningReplayPolicy | None = None


@dataclass(frozen=True, slots=True)
class ResolvedThinkingHistory:
    """Saved preference, effective UI state, and provider-ready owner groups."""

    saved_policy: ThinkingHistoryPolicy
    effective_policy: EffectiveThinkingHistoryPolicy
    groups: tuple[ThinkingOwnerGroup, ...] = field(default=(), repr=False)


def effective_thinking_history_policy(
    policy: object,
    *,
    continuation_required: bool = False,
) -> EffectiveThinkingHistoryPolicy:
    """Resolve the effective replay policy without changing the saved value.

    Args:
        policy: Saved preference to normalize as Auto, Include, or Exclude.
        continuation_required: Whether provider continuation requires replay.

    Returns:
        Required when continuation demands replay; otherwise the normalized
        saved preference.
    """

    saved = normalize_thinking_history_policy(policy)
    return "required" if continuation_required else saved


def _claims_local_compatibility(
    block: DisplayableThinkingBlock,
    target: ThinkingReplayTarget,
) -> bool:
    ollama = {"ollama", "local_ollama"}
    return (
        (target.provider.lower() in ollama) == (block.provider.lower() in ollama)
        and supports_local_reasoning(target.provider, target.model)
        and supports_local_reasoning(block.provider, block.model)
        and target.model == block.model
        and target.protocol == block.protocol
        and target.disposition == "displayable"
        and type(target.round_trip_version) is int
        and target.round_trip_version in SUPPORTED_THINKING_ENVELOPE_VERSIONS
    )


def _safe_start_anchored_text(text: str) -> bool:
    lowered = text.lower()
    return "<think" not in lowered and "</think" not in lowered


def resolve_thinking_history(
    *,
    target: ThinkingReplayTarget,
    policy: object,
    sidecars: tuple[ProviderThinkingSidecar, ...] = (),
    continuation_required: bool = False,
    required_owner_ids: frozenset[str] = frozenset(),
) -> ResolvedThinkingHistory:
    """Resolve optional replay without changing its saved conversation policy.

    Args:
        target: Frozen provider and model compatibility facts for this send.
        policy: Saved conversation replay preference to normalize.
        sidecars: Canonical thinking envelopes paired with assistant owners.
        continuation_required: Whether provider continuation requires replay.
        required_owner_ids: Owners whose compatible protected continuation was validated.

    Returns:
        The saved and effective policies plus compatible owner groups.

    Raises:
        TypeError: If the target or a sidecar is not canonical.
        ValueError: If more than one sidecar claims the same owner.
        ThinkingHistorySerializationError: If Include requires replay of a
            block that cannot be serialized safely for the selected target.
    """

    if not isinstance(target, ThinkingReplayTarget):
        raise TypeError("target must be a ThinkingReplayTarget.")
    saved = normalize_thinking_history_policy(policy)
    effective = effective_thinking_history_policy(
        saved,
        continuation_required=continuation_required,
    )
    if saved == "exclude" or (
        saved == "auto"
        and target.reasoning_replay is not None
        and target.reasoning_replay.mode == "off"
    ):
        return ResolvedThinkingHistory(saved, effective)

    groups: list[ThinkingOwnerGroup] = []
    seen_owners: set[str] = set()
    for sidecar in tuple(sidecars):
        if not isinstance(sidecar, ProviderThinkingSidecar):
            raise TypeError("thinking sidecars must be canonical.")
        if sidecar.owner_message_id in seen_owners:
            raise ValueError("Thinking owner IDs must be unique.")
        seen_owners.add(sidecar.owner_message_id)
        resolved: list[ResolvedThinkingBlock] = []
        for block in sidecar.envelope.blocks:
            if not isinstance(block, DisplayableThinkingBlock):
                continue
            if not block.prefill_replay_eligible:
                if (
                    saved == "include"
                    and sidecar.owner_message_id not in required_owner_ids
                ):
                    raise ThinkingHistorySerializationError(_SERIALIZATION_ERROR)
                continue
            if block.status != "complete" or not _claims_local_compatibility(
                block, target
            ):
                continue
            # Saved aggregate tool traces have no exact tool-call owner here.
            if block.source_format.endswith(":tool_call"):
                continue
            structured_field = (
                "reasoning"
                if target.provider.lower() in {"ollama", "local_ollama"}
                else "reasoning_content"
            )
            safely_serializable = (
                block.source_format == _START_ANCHORED_FORMAT
                and _safe_start_anchored_text(block.text)
            ) or block.source_format == structured_field
            if not safely_serializable:
                if saved == "include":
                    raise ThinkingHistorySerializationError(_SERIALIZATION_ERROR)
                continue
            resolved.append(
                ResolvedThinkingBlock(
                    owner_message_id=sidecar.owner_message_id,
                    source_format=block.source_format,
                    text=block.text,
                )
            )
        if len({block.source_format for block in resolved}) > 1:
            if saved == "include":
                raise ThinkingHistorySerializationError(_SERIALIZATION_ERROR)
            continue
        if resolved:
            groups.append(ThinkingOwnerGroup(sidecar.owner_message_id, tuple(resolved)))
    return ResolvedThinkingHistory(saved, effective, tuple(groups))


def serialize_start_anchored_thinking(
    visible_answer: object,
    group: ThinkingOwnerGroup,
) -> str:
    """Return exact local chat-template source encoding for one owner.

    Args:
        visible_answer: Visible assistant answer to place after thinking.
        group: Compatible start-anchored blocks owned by that answer.

    Returns:
        The local chat-template source containing thinking followed by the
        visible answer.

    Raises:
        ThinkingHistorySerializationError: If the answer is not text or a
            block cannot be serialized safely as start-anchored thinking.
    """

    if type(visible_answer) is not str:
        raise ThinkingHistorySerializationError(_SERIALIZATION_ERROR)
    parts: list[str] = []
    for block in group.blocks:
        if (
            block.source_format != _START_ANCHORED_FORMAT
            or not _safe_start_anchored_text(block.text)
        ):
            raise ThinkingHistorySerializationError(_SERIALIZATION_ERROR)
        parts.append(f"<think>{block.text}</think>")
    parts.append(visible_answer)
    return "\n".join(parts)


def serialize_thinking_message(
    message: Mapping[str, Any],
    group: ThinkingOwnerGroup,
) -> dict[str, Any]:
    """Encode complete canonical blocks without changing a structured answer.

    Args:
        message: Assistant message whose visible content owns the thinking.
        group: Compatible complete thinking blocks for that exact owner.

    Returns:
        A message copy with start-anchored thinking encoded in ``content`` or
        structured thinking in its declared separate field. Separate-field
        encoding leaves the visible answer unchanged.

    Raises:
        ThinkingHistorySerializationError: If the group mixes source encodings,
            uses an unsupported format, or cannot safely encode start-anchored
            thinking alongside the supplied answer.
    """
    row = dict(message)
    formats = {block.source_format for block in group.blocks}
    if formats == {_START_ANCHORED_FORMAT}:
        row["content"] = serialize_start_anchored_thinking(row.get("content"), group)
    elif len(formats) == 1 and formats <= {"reasoning_content", "reasoning"}:
        row[next(iter(formats))] = "\n".join(block.text for block in group.blocks)
    else:
        raise ThinkingHistorySerializationError(_SERIALIZATION_ERROR)
    return row
