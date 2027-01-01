"""Anthropic signed thinking block capture, streaming tracking, and replay (TASK-48302, ADR-425)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

ANTHROPIC_THINKING_BLOCKS_KEY = "anthropic_thinking_blocks"


def _normalize_one_thinking_block(block: object) -> dict[str, str] | None:
    """Validate and copy a single Anthropic thinking or redacted_thinking block."""
    if not isinstance(block, Mapping):
        return None
    block_type = block.get("type")
    if block_type == "thinking":
        thinking = block.get("thinking")
        signature = block.get("signature")
        if (
            isinstance(thinking, str)
            and isinstance(signature, str)
            and bool(signature.strip())
        ):
            return {
                "type": "thinking",
                "thinking": thinking,
                "signature": signature,
            }
        return None
    if block_type == "redacted_thinking":
        data = block.get("data")
        if isinstance(data, str) and bool(data.strip()):
            return {"type": "redacted_thinking", "data": data}
        return None
    return None


def extract_anthropic_thinking_blocks(
    content_blocks: object,
) -> list[dict[str, str]]:
    """Extract ordered valid signed thinking and redacted_thinking blocks."""
    if not isinstance(content_blocks, Sequence) or isinstance(
        content_blocks, (str, bytes)
    ):
        return []
    out: list[dict[str, str]] = []
    for raw in content_blocks:
        normalized = _normalize_one_thinking_block(raw)
        if normalized is not None:
            out.append(normalized)
    return out


def extract_anthropic_thinking_text(
    thinking_blocks: Sequence[Mapping[str, Any]],
) -> str:
    """Return visible thinking prose only, excluding signatures and redacted blobs."""
    parts = [
        str(block["thinking"])
        for block in thinking_blocks
        if block.get("type") == "thinking" and isinstance(block.get("thinking"), str)
    ]
    return "\n".join(part for part in parts if part).strip()


def replay_anthropic_thinking_blocks(msg: Mapping[str, Any]) -> list[dict[str, str]]:
    """Read and validate Anthropic thinking blocks carried on an assistant turn.

    Checks ``msg["anthropic_thinking_blocks"]`` first (non-streaming shape),
    then scans ``msg["tool_calls"]`` for the first entry carrying
    ``"anthropic_thinking_blocks"`` (streamed gateway accumulator shape,
    mirroring ``cohere_tool_plan`` and ``google_thought_signature``).
    """
    raw_blocks = msg.get(ANTHROPIC_THINKING_BLOCKS_KEY)
    if not raw_blocks:
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, Sequence) and not isinstance(
            tool_calls, (str, bytes)
        ):
            for call in tool_calls:
                if isinstance(call, Mapping) and call.get(
                    ANTHROPIC_THINKING_BLOCKS_KEY
                ):
                    raw_blocks = call[ANTHROPIC_THINKING_BLOCKS_KEY]
                    break
    return extract_anthropic_thinking_blocks(raw_blocks)


def attach_anthropic_thinking_to_message(
    message_payload: dict[str, Any],
    content_blocks: object,
) -> None:
    """Attach captured signed thinking blocks and visible reasoning to a response dict."""
    blocks = extract_anthropic_thinking_blocks(content_blocks)
    if not blocks:
        return
    message_payload[ANTHROPIC_THINKING_BLOCKS_KEY] = deepcopy(blocks)
    reasoning_text = extract_anthropic_thinking_text(blocks)
    if reasoning_text:
        message_payload["reasoning_content"] = reasoning_text
    tool_calls = message_payload.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls and isinstance(tool_calls[0], dict):
        tool_calls[0][ANTHROPIC_THINKING_BLOCKS_KEY] = deepcopy(blocks)


def strip_anthropic_thinking_extras(
    messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Strip Anthropic-private thinking extras for non-Anthropic providers."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        has_msg_extra = ANTHROPIC_THINKING_BLOCKS_KEY in msg
        tool_calls = msg.get("tool_calls")
        has_call_extra = (
            isinstance(tool_calls, Sequence)
            and not isinstance(tool_calls, (str, bytes))
            and any(
                isinstance(call, Mapping)
                and ANTHROPIC_THINKING_BLOCKS_KEY in call
                for call in tool_calls
            )
        )
        if not has_msg_extra and not has_call_extra:
            cleaned.append(dict(msg))
            continue
        copied = {
            k: v for k, v in msg.items() if k != ANTHROPIC_THINKING_BLOCKS_KEY
        }
        if has_call_extra and isinstance(tool_calls, Sequence):
            copied["tool_calls"] = [
                {
                    ck: cv
                    for ck, cv in call.items()
                    if ck != ANTHROPIC_THINKING_BLOCKS_KEY
                }
                if isinstance(call, Mapping)
                else call
                for call in tool_calls
            ]
        cleaned.append(copied)
    return cleaned


class AnthropicStreamThinkingTracker:
    """Track Anthropic SSE thinking/redacted_thinking blocks for one stream."""

    def __init__(self) -> None:
        self._blocks_by_index: dict[int, dict[str, str]] = {}
        self._attached_to_tool = False
        self._attached_snapshot: list[dict[str, str]] = []

    def on_block_start(self, index: int | None, block: Mapping[str, Any]) -> str:
        """Record a ``thinking`` or ``redacted_thinking`` block start.

        Returns:
            Initial visible ``thinking`` text to emit as ``reasoning_content``
            (always ``""`` for ``redacted_thinking`` or non-thinking blocks).
        """
        if index is None:
            return ""
        block_type = block.get("type")
        if block_type == "thinking":
            initial_thinking = str(block.get("thinking") or "")
            initial_signature = str(block.get("signature") or "")
            self._blocks_by_index[index] = {
                "type": "thinking",
                "thinking": initial_thinking,
                "signature": initial_signature,
            }
            return initial_thinking
        if block_type == "redacted_thinking":
            self._blocks_by_index[index] = {
                "type": "redacted_thinking",
                "data": str(block.get("data") or ""),
            }
            return ""
        return ""

    def on_block_delta(self, index: int | None, delta: Mapping[str, Any]) -> str:
        """Apply ``thinking_delta`` or ``signature_delta`` to a tracked block.

        Returns:
            Visible ``thinking`` delta text to emit as ``reasoning_content``
            (always ``""`` for ``signature_delta`` or other deltas).
        """
        if index is None:
            return ""
        delta_type = delta.get("type")
        if delta_type == "thinking_delta":
            piece = delta.get("thinking")
            if isinstance(piece, str) and piece:
                slot = self._blocks_by_index.setdefault(
                    index, {"type": "thinking", "thinking": "", "signature": ""}
                )
                if slot.get("type") == "thinking":
                    slot["thinking"] += piece
                return piece
            return ""
        if delta_type == "signature_delta":
            sig_piece = delta.get("signature")
            if isinstance(sig_piece, str) and sig_piece:
                slot = self._blocks_by_index.setdefault(
                    index, {"type": "thinking", "thinking": "", "signature": ""}
                )
                if slot.get("type") == "thinking":
                    slot["signature"] += sig_piece
            return ""
        return ""

    def snapshot_blocks(self) -> list[dict[str, str]]:
        """Return ordered validated blocks captured so far."""
        ordered = [self._blocks_by_index[i] for i in sorted(self._blocks_by_index)]
        return extract_anthropic_thinking_blocks(ordered)

    def attach_to_first_tool_fragment(self, fragment: dict[str, Any]) -> None:
        """Attach captured thinking blocks onto the first ``tool_use`` fragment."""
        if self._attached_to_tool:
            return
        blocks = self.snapshot_blocks()
        if blocks:
            fragment[ANTHROPIC_THINKING_BLOCKS_KEY] = deepcopy(blocks)
            self._attached_snapshot = deepcopy(blocks)
            self._attached_to_tool = True

    def final_tool_thinking_fragment(self) -> list[dict[str, Any]] | None:
        """Emit an updated index-0 fragment if interleaved thinking arrived after tool_use."""
        blocks = self.snapshot_blocks()
        if not blocks or blocks == self._attached_snapshot:
            return None
        self._attached_snapshot = deepcopy(blocks)
        self._attached_to_tool = True
        return [{"index": 0, ANTHROPIC_THINKING_BLOCKS_KEY: deepcopy(blocks)}]
