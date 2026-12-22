"""Pure ownership and visual-order projections for Console Assistant turns."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Iterator
from uuid import NAMESPACE_URL, uuid5

import regex

from tldw_chatbook.Chat.console_chat_models import (
    ConsoleActivityStatus,
    ConsoleChatMessage,
    ConsoleMessageRole,
    ConsoleThinkingActivityRef,
)
from tldw_chatbook.Provider_Contract.thinking_blocks import (
    DisplayableThinkingBlock,
    ProprietaryThinkingBlock,
    ThinkingEnvelope,
)


_THINKING_STATUS: dict[str, ConsoleActivityStatus] = {
    "complete": "done",
    "stopped": "stopped",
    "failed": "failed",
}


def thinking_activity_id(*, assistant_message_id: str, block_id: str) -> str:
    """Return a deterministic UI-safe identity for one Assistant block."""
    identity = json.dumps(
        (assistant_message_id, block_id), ensure_ascii=False, separators=(",", ":")
    )
    return f"thinking-{uuid5(NAMESPACE_URL, identity).hex}"


#: TASK-47854: the most of a live thinking block the transcript paints. The
#: whole text was wrapped on every 0.2 s refresh: 258 ms a refresh at 182k
#: characters (235x52), so a long block left the Console behind its own
#: refreshes and a click waited seconds. The full text is painted once the
#: block ends, and copy always takes all of it.
LIVE_THINKING_TAIL_CHARS = 6000


def live_thinking_view(text: str, status: str) -> str:
    """Return what a thinking body paints: a live block's end, else all of it."""
    if status != "live" or len(text) <= LIVE_THINKING_TAIL_CHARS:
        return text
    tail = text[_char_start(text, len(text) - LIVE_THINKING_TAIL_CHARS) :]
    hidden = len(text) - len(tail)
    return f"… {hidden:,} earlier characters, shown in full when thinking ends\n{tail}"


#: TASK-47855: past this many characters a live block folds to its title,
#: which says its size and its latest words: minutes of reasoning filled the
#: transcript. A block the user opens or closes stays as they left it.
LIVE_THINKING_FOLD_CHARS = 1200


def live_thinking_label(text: str) -> str:
    """Title a live block: its live size and a preview of its latest words."""
    words = " ".join(text[_char_start(text, len(text) - 160) :].split())
    preview = words[_char_start(words, len(words) - 72) :]
    return f"Thinking · {len(text):,} chars · …{preview}"


_GRAPHEME = regex.compile(r"\X")
_REGIONAL_INDICATOR = regex.compile(r"\p{Regional_Indicator}")


def _char_start(text: str, start: int) -> int:
    """Move a cut at ``start`` to the first grapheme boundary at or after it.

    A2 review rounds 1-2: a tail cut inside a character (a combining or
    spacing mark, a skin tone, a keycap, a tag sequence, a ZWJ sequence, half
    a flag) painted half of it. Only a window around the cut is segmented; it
    starts before any regional-indicator run so flags pair from the run's
    start.

    ponytail: one grapheme longer than the 64-code-point window (Zalgo text)
    keeps the raw cut.
    """
    start = max(0, start)
    if start == 0 or start >= len(text):
        return min(start, len(text))
    origin = max(0, start - 32)
    while origin and _REGIONAL_INDICATOR.match(text, origin - 1):
        origin -= 1
    for match in _GRAPHEME.finditer(text, origin, start + 64):
        if match.start() >= start:
            return match.start()
    return start


def thinking_is_long(assistant: ConsoleChatMessage, block_id: str) -> bool:
    """Whether one displayable block is past ``LIVE_THINKING_FOLD_CHARS``."""
    return any(
        isinstance(block, DisplayableThinkingBlock)
        and block.block_id == block_id
        and len(block.text) > LIVE_THINKING_FOLD_CHARS
        for block in getattr(assistant.thinking, "blocks", ())
    )


def project_thinking_activities(
    *,
    assistant: ConsoleChatMessage,
    live_block_id: str | None = None,
) -> tuple[ConsoleThinkingActivityRef, ...]:
    """Project only supported envelope evidence into trusted activity refs."""
    if assistant.role is not ConsoleMessageRole.ASSISTANT:
        raise ValueError("Thinking activities require an ASSISTANT owner")
    envelope = assistant.thinking
    if not isinstance(envelope, ThinkingEnvelope):
        return ()

    refs: list[ConsoleThinkingActivityRef] = []
    for block in envelope.blocks:
        if isinstance(block, ProprietaryThinkingBlock):
            status: ConsoleActivityStatus = "unavailable"
        elif isinstance(block, DisplayableThinkingBlock):
            status = (
                "live"
                if block.block_id == live_block_id
                else _THINKING_STATUS[block.status]
            )
        else:  # ThinkingEnvelope rejects this, but presentation still fails closed.
            continue
        refs.append(
            ConsoleThinkingActivityRef(
                activity_id=thinking_activity_id(
                    assistant_message_id=(
                        assistant.persisted_message_id or assistant.id
                    ),
                    block_id=block.block_id,
                ),
                assistant_message_id=assistant.id,
                block_id=block.block_id,
                label=(
                    live_thinking_label(block.text) if status == "live" else "Thinking"
                ),
                status=status,
            )
        )
    return tuple(refs)


@dataclass(frozen=True, slots=True)
class ConsoleAssistantTurn:
    """An Assistant message and its immediately following agent tool activities."""

    assistant: ConsoleChatMessage
    activities: tuple[ConsoleChatMessage, ...] = ()

    def __post_init__(self) -> None:
        """Validate the causal roles and freeze the activity collection."""
        activities = tuple(self.activities)
        object.__setattr__(self, "activities", activities)
        if self.assistant.role != ConsoleMessageRole.ASSISTANT:
            raise ValueError("ConsoleAssistantTurn owner must have role ASSISTANT")
        if any(activity.role != ConsoleMessageRole.TOOL for activity in activities):
            raise ValueError("ConsoleAssistantTurn activities must have role TOOL")

    @property
    def owned_message_ids(self) -> tuple[str, ...]:
        """Return causal membership: Assistant id, then activity ids."""
        return (self.assistant.id, *(activity.id for activity in self.activities))


@dataclass(frozen=True, slots=True)
class ConsoleTranscriptUnit:
    """One standalone message or one grouped Assistant turn."""

    standalone: ConsoleChatMessage | None = None
    assistant_turn: ConsoleAssistantTurn | None = None

    def __post_init__(self) -> None:
        """Require exactly one transcript-unit payload."""
        if (self.standalone is None) == (self.assistant_turn is None):
            raise ValueError(
                "ConsoleTranscriptUnit requires exactly one of standalone or "
                "assistant_turn"
            )

    @classmethod
    def for_standalone(cls, message: ConsoleChatMessage) -> "ConsoleTranscriptUnit":
        """Create a unit containing one ungrouped message."""
        return cls(standalone=message)

    @classmethod
    def for_assistant_turn(
        cls,
        turn: ConsoleAssistantTurn,
    ) -> "ConsoleTranscriptUnit":
        """Create a unit containing one Assistant turn."""
        return cls(assistant_turn=turn)


def ordered_assistant_activities(
    turn: ConsoleAssistantTurn,
    *,
    live_block_id: str | None = None,
) -> tuple[ConsoleChatMessage | ConsoleThinkingActivityRef, ...]:
    """Merge thinking refs using only explicit model-round ownership.

    A block precedes the first activity owned by its round. Unanchored blocks
    are kept together before wholly unowned activity rows, or immediately
    before trailing unowned rows after the last explicitly owned round.
    """
    refs = project_thinking_activities(
        assistant=turn.assistant,
        live_block_id=live_block_id,
    )
    if not refs:
        return turn.activities

    blocks = turn.assistant.thinking
    assert isinstance(blocks, ThinkingEnvelope)
    ordered: list[ConsoleChatMessage | ConsoleThinkingActivityRef] = []
    emitted_rounds: set[int] = set()
    remaining_owned = sum(
        activity.activity_round_ordinal is not None for activity in turn.activities
    )

    def append_through(round_ordinal: int | None = None) -> None:
        for block, ref in zip(blocks.blocks, refs):
            if block.round_ordinal in emitted_rounds or (
                round_ordinal is not None and block.round_ordinal > round_ordinal
            ):
                continue
            ordered.append(ref)
            emitted_rounds.add(block.round_ordinal)

    for activity in turn.activities:
        round_ordinal = activity.activity_round_ordinal
        if round_ordinal is not None:
            append_through(round_ordinal)
            remaining_owned -= 1
        elif remaining_owned == 0:
            append_through()
        ordered.append(activity)

    append_through()
    return tuple(ordered)


def group_console_transcript_messages(
    messages: Iterable[ConsoleChatMessage],
) -> tuple[ConsoleTranscriptUnit, ...]:
    """Group each Assistant with only its immediately following agent tools.

    User-owned raw CLI markers remain standalone and close a pending Assistant
    turn even though their display role is TOOL.

    Args:
        messages: Active-path messages in causal store order.

    Returns:
        Immutable transcript units in the supplied order. Message objects are
        retained by identity and are not mutated.
    """
    units: list[ConsoleTranscriptUnit] = []
    assistant: ConsoleChatMessage | None = None
    activities: list[ConsoleChatMessage] = []

    for message in messages:
        if (
            assistant is not None
            and message.role == ConsoleMessageRole.TOOL
            and (
                message.raw_cli_presentation is None
                or (
                    message.raw_cli_presentation.caller == "model"
                    and message.activity_presentation is not None
                    and bool(message.activity_presentation.call_id)
                )
            )
        ):
            activities.append(message)
            continue

        if assistant is not None:
            units.append(
                ConsoleTranscriptUnit.for_assistant_turn(
                    ConsoleAssistantTurn(assistant, tuple(activities))
                )
            )
            assistant = None
            activities = []

        if message.role == ConsoleMessageRole.ASSISTANT:
            assistant = message
        else:
            units.append(ConsoleTranscriptUnit.for_standalone(message))

    if assistant is not None:
        units.append(
            ConsoleTranscriptUnit.for_assistant_turn(
                ConsoleAssistantTurn(assistant, tuple(activities))
            )
        )

    return tuple(units)


def build_transcript_unit_spans(
    messages: list[ConsoleChatMessage],
    units: Iterable[ConsoleTranscriptUnit] | None = None,
) -> tuple[tuple[int, int, str, tuple[str, ...]], ...]:
    """Build one causal span lookup entry per message index."""
    index_by_id = {message.id: offset for offset, message in enumerate(messages)}
    spans: list[tuple[int, int, str, tuple[str, ...]] | None] = [None] * len(messages)
    if units is None:
        units = group_console_transcript_messages(messages)
    for unit in units:
        if unit.standalone is not None:
            standalone = unit.standalone
            start = index_by_id[standalone.id]
            spans[start] = (start, start + 1, standalone.id, (standalone.id,))
            continue
        turn = unit.assistant_turn
        assert turn is not None
        start = index_by_id[turn.assistant.id]
        end = start + len(turn.owned_message_ids)
        span = (start, end, turn.assistant.id, turn.owned_message_ids)
        spans[start:end] = [span] * (end - start)
    return tuple(
        span
        if span is not None
        else (index, index + 1, messages[index].id, (messages[index].id,))
        for index, span in enumerate(spans)
    )


def visual_messages(
    units: Iterable[ConsoleTranscriptUnit],
) -> Iterator[ConsoleChatMessage]:
    """Yield messages in navigation order, with activities before the answer.

    Args:
        units: Grouped transcript units in causal order.

    Returns:
        An iterator that yields each unit's activities before its Assistant
        answer while preserving standalone message order.
    """
    for unit in units:
        if unit.standalone is not None:
            yield unit.standalone
            continue

        turn = unit.assistant_turn
        assert turn is not None  # The dataclass invariant narrows the union here.
        yield from turn.activities
        yield turn.assistant
