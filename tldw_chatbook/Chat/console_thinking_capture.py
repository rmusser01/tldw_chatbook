"""Pure round-owned capture of explicit Console provider thinking events."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from tldw_chatbook.Chat.console_provider_gateway import (
    ProviderProprietaryThinkingEvidence,
    ProviderStreamItem,
    ProviderThinkingCaptureError,
    ProviderThinkingDelta,
    ProviderToolCallProgress,
    ProviderToolCalls,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    MAX_THINKING_ENVELOPE_BYTES,
    MAX_THINKING_TEXT_BYTES,
    DisplayableThinkingBlock,
    ProprietaryThinkingBlock,
    ThinkingBlock,
    ThinkingEnvelope,
    ThinkingEnvelopeValidationError,
    ThinkingStatus,
    canonical_json_text_bytes,
    dump_thinking_blocks_json,
)

if TYPE_CHECKING:
    from tldw_chatbook.Chat.console_thinking_history import ProviderThinkingSidecar

CALL_THINKING_KEY = "_tldw_call_thinking"


def consume_call_thinking(
    messages: Sequence[Mapping[str, Any]], *, owner_key: str
) -> tuple[list[dict[str, Any]], tuple[ProviderThinkingSidecar, ...]]:
    """Extract ephemeral call envelopes before provider and trace preparation.

    Args:
        messages: Semantic message mappings, optionally carrying a canonical
            envelope under ``CALL_THINKING_KEY``.
        owner_key: Temporary row field used to bind each extracted envelope to
            its assistant owner during subsequent request preparation.

    Returns:
        Message copies with internal call envelopes removed, together with
        canonical sidecars for nonempty envelopes. Each sidecar's owner is
        the envelope's first block identifier; input messages are unchanged.

    Raises:
        ValueError: If an internal call value is not a ThinkingEnvelope or its
            message does not have the assistant role.
    """
    from tldw_chatbook.Chat.console_thinking_history import ProviderThinkingSidecar

    rows: list[dict[str, Any]] = []
    sidecars: list[ProviderThinkingSidecar] = []
    for message in messages:
        row = dict(message)
        envelope = row.pop(CALL_THINKING_KEY, None)
        if envelope is not None:
            if (
                not isinstance(envelope, ThinkingEnvelope)
                or row.get("role") != "assistant"
            ):
                raise ValueError("Call thinking must belong to an assistant envelope.")
            if envelope.blocks:
                owner = envelope.blocks[0].block_id
                row[owner_key] = owner
                sidecars.append(ProviderThinkingSidecar(owner, envelope))
        rows.append(row)
    return rows, tuple(sidecars)


@dataclass(frozen=True, slots=True)
class ThinkingCaptureUpdate:
    """One immutable live or terminal capture projection."""

    envelope: ThinkingEnvelope | None = field(default=None, repr=False)
    changed_block_id: str | None = None
    collapse_boundary_reached: bool = False
    terminal: bool = False


class ThinkingCapture:
    """Accumulate only typed provider evidence for one assistant generation."""

    def __init__(
        self,
        *,
        assistant_owner_id: str,
        initial_envelope: ThinkingEnvelope | None = None,
        initial_round_ordinal: int = 0,
    ) -> None:
        if type(assistant_owner_id) is not str or not assistant_owner_id:
            raise ValueError("assistant_owner_id must be a non-empty string")
        if initial_envelope is not None:
            if not isinstance(initial_envelope, ThinkingEnvelope):
                raise ValueError("Invalid initial thinking envelope.")
            dump_thinking_blocks_json(initial_envelope)
        if type(initial_round_ordinal) is not int or initial_round_ordinal < 0:
            raise ValueError("Invalid initial thinking round.")
        self._owner_digest = hashlib.sha256(
            assistant_owner_id.encode("utf-8")
        ).hexdigest()[:20]
        self._capture_namespace = uuid4().hex
        self._blocks: tuple[ThinkingBlock, ...] = (
            initial_envelope.blocks if initial_envelope else ()
        )
        self._round_ordinal = max(
            initial_round_ordinal,
            max((block.round_ordinal + 1 for block in self._blocks), default=0),
        )
        self._sequence = 0
        self._boundary_reached = False
        self._collapsed_block_ids: set[str] = set()
        self._terminal_outcome: ThinkingStatus | None = None
        # task-33081: exact running totals for the incremental text-append
        # path -- raw UTF-8 for the per-block validator cap, canonical JSON
        # bytes for the envelope cap. See observe_thinking_delta.
        self._append_text_bytes: int | None = None
        self._envelope_canonical_bytes = 0

    def snapshot(self) -> ThinkingCaptureUpdate:
        """Return the current process-local projection without changing it."""
        return ThinkingCaptureUpdate(
            envelope=self._envelope(),
            terminal=self._terminal_outcome is not None,
        )

    def checkpoint(self) -> tuple[object, ...]:
        """Return an opaque point that ``restore`` rolls back to (TASK-42472)."""
        return (
            self._blocks,
            self._round_ordinal,
            self._boundary_reached,
            frozenset(self._collapsed_block_ids),
        )

    def restore(self, point: tuple[object, ...]) -> ThinkingCaptureUpdate:
        """Discard what a failed model call captured after ``point``.

        Block ids keep counting up, so a discarded block's id is never reused.
        """
        self._require_live()
        blocks, self._round_ordinal, self._boundary_reached, collapsed = point
        if blocks:
            self._install(blocks)
        else:
            self._blocks = ()
            self._append_text_bytes = None
            self._envelope_canonical_bytes = 0
        self._collapsed_block_ids = set(collapsed)
        return self._update()

    def observe(self, item: ProviderStreamItem) -> ThinkingCaptureUpdate:
        """Route one provider stream item through the explicit evidence seam."""
        self._require_live()
        if isinstance(item, ProviderThinkingDelta):
            return self.observe_thinking_delta(item)
        if isinstance(item, ProviderProprietaryThinkingEvidence):
            return self.observe_proprietary_evidence(item)
        if isinstance(item, ProviderToolCalls):
            return self.observe_tool()
        if isinstance(item, ProviderToolCallProgress):  # activity (PR #4319 review)
            return ThinkingCaptureUpdate()
        if type(item) is str:
            return self.observe_answer(item)
        raise TypeError("Unsupported provider stream item.")

    def observe_thinking_delta(
        self, event: ProviderThinkingDelta
    ) -> ThinkingCaptureUpdate:
        """Append one adapter-approved displayable delta to the current round."""
        self._require_live()
        current = self._current_block()
        if current is None:
            candidate: ThinkingBlock = DisplayableThinkingBlock(
                block_id=self._next_block_id(),
                round_ordinal=self._round_ordinal,
                provider=event.provider,
                model=event.model,
                protocol=event.protocol,
                source_format=event.source_format,
                status="complete",
                text=event.text,
                prefill_replay_eligible=event.prefill_replay_eligible,
            )
            self._install((*self._blocks, candidate))
        elif isinstance(current, DisplayableThinkingBlock) and (
            current.provider,
            current.model,
            current.protocol,
            current.source_format,
        ) == (
            event.provider,
            event.model,
            event.protocol,
            event.source_format,
        ):
            # task-33081: a text-append cannot change the envelope's
            # structure -- only the current block's text grows -- so the
            # full canonical encode/parse/encode round-trip per delta (which
            # made long reasoning streams quadratic) reduces to these exact
            # incremental size checks. Structural changes still run the
            # full validation in _install.
            candidate_text = current.text + event.text
            delta_bytes = len(event.text.encode("utf-8"))
            if self._append_text_bytes is None:
                self._append_text_bytes = len(current.text.encode("utf-8"))
            append_total = self._append_text_bytes + delta_bytes
            # Appending text to the last block grows the canonical document
            # by exactly this delta's escaped contribution (JSON string
            # escaping is context-free), so the envelope cap is enforced
            # exactly -- no fixed structural reserve, no per-delta dump
            # (Qodo round: both the earlier 128 KiB reserve, which rejected
            # valid near-limit captures, and raw-byte counting, which let
            # control-character streams overshoot the canonical cap).
            envelope_total = (
                self._envelope_canonical_bytes
                + canonical_json_text_bytes(event.text)
            )
            if (
                not candidate_text
                or append_total > MAX_THINKING_TEXT_BYTES
                or envelope_total > MAX_THINKING_ENVELOPE_BYTES
            ):
                self._capture_failed()
            self._append_text_bytes = append_total
            self._envelope_canonical_bytes = envelope_total
            candidate = replace(current, text=candidate_text)
            self._blocks = (*self._blocks[:-1], candidate)
        else:
            self._capture_failed()
        return self._evidence_update(candidate.block_id)

    def observe_proprietary_evidence(
        self, event: ProviderProprietaryThinkingEvidence
    ) -> ThinkingCaptureUpdate:
        """Record one content-free proprietary occurrence per model round."""
        self._require_live()
        current = self._current_block()
        if isinstance(current, ProprietaryThinkingBlock):
            if (
                current.provider,
                current.model,
                current.protocol,
                current.source_format,
            ) != (
                event.provider,
                event.model,
                event.protocol,
                event.source_format,
            ):
                self._capture_failed()
            return self._evidence_update(current.block_id)
        if current is not None:
            self._capture_failed()
        candidate = ProprietaryThinkingBlock(
            block_id=self._next_block_id(),
            round_ordinal=self._round_ordinal,
            provider=event.provider,
            model=event.model,
            protocol=event.protocol,
            source_format=event.source_format,
            status="complete",
        )
        self._install((*self._blocks, candidate))
        return self._evidence_update(candidate.block_id)

    def observe_answer(self, content: str) -> ThinkingCaptureUpdate:
        """Mark the current round's first visible-answer boundary."""
        self._require_live()
        if type(content) is not str:
            raise TypeError("Provider answer chunks must be strings.")
        if content:
            return self._mark_boundary()
        return self._update()

    def observe_tool(self) -> ThinkingCaptureUpdate:
        """Close the current primary model round at its tool-call seam."""
        self._require_live()
        update = self._mark_boundary()
        current = self._current_block()
        if (
            isinstance(current, DisplayableThinkingBlock)
            and current.provider
            in {
                "llama_cpp",
                "local_llamacpp",
                "vllm",
                "local_vllm",
                "ollama",
                "local_ollama",
                "strata",
                "polystrata",
            }
            and current.source_format
            in {"start_anchored_think", "reasoning_content", "reasoning"}
        ):
            self._install(
                tuple(
                    replace(block, source_format=block.source_format + ":tool_call")
                    if block.block_id == current.block_id
                    else block
                    for block in self._blocks
                )
            )
            update = replace(update, envelope=self._envelope())
        self._round_ordinal += 1
        self._boundary_reached = False
        return update

    def settle(
        self, outcome: Literal["complete", "stopped", "failed"]
    ) -> ThinkingCaptureUpdate:
        """Freeze terminal block status without fabricating absent evidence."""
        if outcome not in {"complete", "stopped", "failed"}:
            raise ValueError("Invalid thinking capture outcome.")
        if self._terminal_outcome is not None:
            if outcome != self._terminal_outcome:
                raise RuntimeError("Thinking capture already settled.")
            return self.snapshot()
        current = self._current_block()
        if current is not None and current.status != outcome:
            self._install((*self._blocks[:-1], replace(current, status=outcome)))
            current = self._current_block()
        collapse_boundary_reached = bool(
            current is not None and current.block_id not in self._collapsed_block_ids
        )
        if collapse_boundary_reached:
            self._collapsed_block_ids.add(current.block_id)
        self._terminal_outcome = outcome
        return ThinkingCaptureUpdate(
            envelope=self._envelope(),
            collapse_boundary_reached=collapse_boundary_reached,
            terminal=True,
        )

    def _current_block(self) -> ThinkingBlock | None:
        if self._blocks and self._blocks[-1].round_ordinal == self._round_ordinal:
            return self._blocks[-1]
        return None

    def _next_block_id(self) -> str:
        block_id = (
            f"thinking-{self._owner_digest}-{self._capture_namespace}-"
            f"{self._round_ordinal}-{self._sequence}"
        )
        self._sequence += 1
        return block_id

    def _install(self, blocks: tuple[ThinkingBlock, ...]) -> None:
        try:
            envelope = ThinkingEnvelope(blocks=blocks)
            dump = dump_thinking_blocks_json(envelope)
        except ThinkingEnvelopeValidationError:
            self._capture_failed()
        self._blocks = blocks
        # task-33081: refresh the incremental append-path counters exactly;
        # this runs only on structural changes, not per text delta. The
        # dump above is the canonical document itself, so its byte length
        # IS the envelope total.
        self._append_text_bytes = None
        self._envelope_canonical_bytes = len(dump.encode("utf-8"))

    def _envelope(self) -> ThinkingEnvelope | None:
        return ThinkingEnvelope(self._blocks) if self._blocks else None

    def _evidence_update(self, block_id: str) -> ThinkingCaptureUpdate:
        collapse_boundary_reached = (
            self._boundary_reached and block_id not in self._collapsed_block_ids
        )
        if collapse_boundary_reached:
            self._collapsed_block_ids.add(block_id)
        return self._update(
            changed_block_id=block_id,
            collapse_boundary_reached=collapse_boundary_reached,
        )

    def _mark_boundary(self) -> ThinkingCaptureUpdate:
        if self._boundary_reached:
            return self._update()
        self._boundary_reached = True
        current = self._current_block()
        if current is not None:
            self._collapsed_block_ids.add(current.block_id)
        return self._update(collapse_boundary_reached=True)

    def _update(
        self,
        *,
        changed_block_id: str | None = None,
        collapse_boundary_reached: bool = False,
    ) -> ThinkingCaptureUpdate:
        return ThinkingCaptureUpdate(
            envelope=self._envelope(),
            changed_block_id=changed_block_id,
            collapse_boundary_reached=collapse_boundary_reached,
        )

    def _require_live(self) -> None:
        if self._terminal_outcome is not None:
            raise RuntimeError("Thinking capture already settled.")

    @staticmethod
    def _capture_failed() -> None:
        raise ProviderThinkingCaptureError("Provider thinking capture failed.")
