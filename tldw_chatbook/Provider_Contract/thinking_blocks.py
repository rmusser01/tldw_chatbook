"""Bounded, canonical storage for Console thinking evidence."""

from __future__ import annotations

import json
from tldw_chatbook.Utils.input_validation import (
    StrictJSONError,
    strict_json_loads,
)
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, cast


THINKING_ENVELOPE_VERSION = 2
SUPPORTED_THINKING_ENVELOPE_VERSIONS = (1, 2)
MAX_THINKING_BLOCKS = 32
MAX_THINKING_TEXT_BYTES = 256 * 1024
MAX_THINKING_ENVELOPE_BYTES = 1024 * 1024
MAX_THINKING_PROVENANCE_CHARS = 200
MAX_THINKING_BLOCK_ID_CHARS = 128
MAX_THINKING_HISTORY_POLICY_CHARS = 64

THINKING_EXPORT_WARNING = (
    "This conversation export contains model thinking or private provider "
    "continuation. Treat it as sensitive conversation data."
)
UNKNOWN_THINKING_HISTORY_POLICY_WARNING = (
    "Unknown thinking history policy was reset to Auto."
)

ThinkingVisibility = Literal["displayable", "proprietary"]
ThinkingStatus = Literal["complete", "stopped", "failed"]
ThinkingHistoryPolicy = Literal["auto", "include", "exclude"]

_INVALID_MESSAGE = "Invalid thinking data: {rule}."
_MALFORMED_WARNING = "Thinking data could not be read: {rule}."
_UNSUPPORTED_WARNING = "Thinking data version is unsupported."
_BLOCK_KEYS = frozenset(
    {
        "block_id",
        "round_ordinal",
        "provider",
        "model",
        "protocol",
        "source_format",
        "status",
        "visibility",
    }
)
_DISPLAYABLE_KEYS = _BLOCK_KEYS | {"text"}
_TOP_LEVEL_KEYS = frozenset({"version", "blocks"})
_CANONICAL_ENCODER = json.JSONEncoder(
    ensure_ascii=False,
    separators=(",", ":"),
    allow_nan=False,
)


class ThinkingEnvelopeValidationError(ValueError):
    """Raised when a thinking envelope is not supported canonical thinking data."""


class ThinkingEnvelopeVersionError(ThinkingEnvelopeValidationError):
    """Raised when round-trip export needs a newer Chatbook version."""


class _InvalidThinking(Exception):
    """Internal content-free validation failure."""


def _fail(rule: str) -> None:
    raise _InvalidThinking(rule)


def _bounded_string(
    value: object, maximum: int, field: str, *, nonblank: bool = True
) -> str:
    if type(value) is not str:
        _fail(field)
    text = cast(str, value)
    if (nonblank and not text.strip()) or len(text) > maximum:
        _fail(field)
    return text


def _bounded_text(value: object) -> str:
    if type(value) is not str:
        _fail("text")
    text = cast(str, value)
    if not text or len(text.encode("utf-8")) > MAX_THINKING_TEXT_BYTES:
        _fail("text")
    return text


def _validate_shared_fields(
    block_id: object,
    round_ordinal: object,
    provider: object,
    model: object,
    protocol: object,
    source_format: object,
    status: object,
) -> None:
    _bounded_string(block_id, MAX_THINKING_BLOCK_ID_CHARS, "block_id")
    if type(round_ordinal) is not int or cast(int, round_ordinal) < 0:
        _fail("round_ordinal")
    for field_name, value in {
        "provider": provider,
        "model": model,
        "protocol": protocol,
        "source_format": source_format,
    }.items():
        _bounded_string(value, MAX_THINKING_PROVENANCE_CHARS, field_name)
    if status not in {"complete", "stopped", "failed"}:
        _fail("status")


@dataclass(frozen=True, slots=True)
class DisplayableThinkingBlock:
    """A displayable reasoning block with exact, bounded text."""

    block_id: str
    round_ordinal: int
    provider: str
    model: str
    protocol: str
    source_format: str
    status: ThinkingStatus
    text: str = field(repr=False)
    prefill_replay_eligible: bool = True
    visibility: Literal["displayable"] = field(default="displayable", init=False)

    def __post_init__(self) -> None:
        try:
            _validate_shared_fields(
                self.block_id,
                self.round_ordinal,
                self.provider,
                self.model,
                self.protocol,
                self.source_format,
                self.status,
            )
            _bounded_text(self.text)
            if type(self.prefill_replay_eligible) is not bool:
                _fail("prefill replay eligibility")
        except _InvalidThinking as error:
            raise ThinkingEnvelopeValidationError(
                _INVALID_MESSAGE.format(rule=error)
            ) from None


@dataclass(frozen=True, slots=True)
class ProprietaryThinkingBlock:
    """Content-free evidence that a provider produced proprietary thinking."""

    block_id: str
    round_ordinal: int
    provider: str
    model: str
    protocol: str
    source_format: str
    status: ThinkingStatus
    visibility: Literal["proprietary"] = field(default="proprietary", init=False)

    def __post_init__(self) -> None:
        try:
            _validate_shared_fields(
                self.block_id,
                self.round_ordinal,
                self.provider,
                self.model,
                self.protocol,
                self.source_format,
                self.status,
            )
        except _InvalidThinking as error:
            raise ThinkingEnvelopeValidationError(
                _INVALID_MESSAGE.format(rule=error)
            ) from None


ThinkingBlock = DisplayableThinkingBlock | ProprietaryThinkingBlock


@dataclass(frozen=True, slots=True)
class ThinkingEnvelope:
    """One ordered collection of terminal thinking blocks."""

    blocks: tuple[ThinkingBlock, ...] = field(repr=False)

    def __post_init__(self) -> None:
        try:
            if type(self.blocks) is not tuple or len(self.blocks) > MAX_THINKING_BLOCKS:
                _fail("blocks")
            block_ids: set[str] = set()
            prior_ordinal = -1
            for block in self.blocks:
                if not isinstance(
                    block, (DisplayableThinkingBlock, ProprietaryThinkingBlock)
                ):
                    _fail("blocks")
                if block.block_id in block_ids or block.round_ordinal <= prior_ordinal:
                    _fail("block ordering")
                block_ids.add(block.block_id)
                prior_ordinal = block.round_ordinal
        except _InvalidThinking as error:
            raise ThinkingEnvelopeValidationError(
                _INVALID_MESSAGE.format(rule=error)
            ) from None


@dataclass(frozen=True, slots=True)
class ThinkingEnvelopeRead:
    """Safe durable-hydration result that never exposes opaque content in repr."""

    envelope: ThinkingEnvelope | None = field(default=None, repr=False)
    opaque_json: str | None = field(default=None, repr=False)
    generation_blocked: bool = field(default=False, repr=False)
    warning: str | None = None

    @property
    def generation_actions_enabled(self) -> bool:
        """Whether actions that could replace durable thinking remain safe."""
        return self.opaque_json is None and not self.generation_blocked


def _strict_json_loads(value: str) -> object:
    # task-32805.5: delegate to the one shared strict loader.
    try:
        return strict_json_loads(value)
    except StrictJSONError:
        _fail("strict JSON")


def _exact_mapping(value: object, keys: frozenset[str]) -> Mapping[str, object]:
    if type(value) is not dict or set(cast(dict[object, object], value)) != keys:
        _fail("allowed keys")
    return cast(Mapping[str, object], value)


def _parse_block(value: object, *, version: int) -> ThinkingBlock:
    if type(value) is not dict:
        _fail("blocks")
    raw = cast(Mapping[str, object], value)
    visibility = raw.get("visibility")
    expected_keys = _DISPLAYABLE_KEYS if visibility == "displayable" else _BLOCK_KEYS
    if (
        version == 2
        and visibility == "displayable"
        and "prefill_replay_eligible" in raw
    ):
        expected_keys = expected_keys | {"prefill_replay_eligible"}
    item = _exact_mapping(value, expected_keys)
    shared = {
        "block_id": _bounded_string(
            item["block_id"], MAX_THINKING_BLOCK_ID_CHARS, "block_id"
        ),
        "round_ordinal": item["round_ordinal"],
        "provider": _bounded_string(
            item["provider"], MAX_THINKING_PROVENANCE_CHARS, "provider"
        ),
        "model": _bounded_string(item["model"], MAX_THINKING_PROVENANCE_CHARS, "model"),
        "protocol": _bounded_string(
            item["protocol"], MAX_THINKING_PROVENANCE_CHARS, "protocol"
        ),
        "source_format": _bounded_string(
            item["source_format"], MAX_THINKING_PROVENANCE_CHARS, "source_format"
        ),
        "status": item["status"],
    }
    if visibility == "displayable":
        text = _bounded_text(item["text"])
        return DisplayableThinkingBlock(
            text=text,
            prefill_replay_eligible=item.get("prefill_replay_eligible", True),
            **shared,
        )  # type: ignore[arg-type]
    if visibility == "proprietary":
        return ProprietaryThinkingBlock(**shared)  # type: ignore[arg-type]
    _fail("visibility")


def _envelope_value(envelope: ThinkingEnvelope) -> dict[str, object]:
    blocks: list[dict[str, object]] = []
    version = 1
    for block in envelope.blocks:
        value: dict[str, object] = {
            "block_id": block.block_id,
            "round_ordinal": block.round_ordinal,
            "provider": block.provider,
            "model": block.model,
            "protocol": block.protocol,
            "source_format": block.source_format,
            "status": block.status,
            "visibility": block.visibility,
        }
        if isinstance(block, DisplayableThinkingBlock):
            value["text"] = block.text
            if not block.prefill_replay_eligible:
                version = 2
                value["prefill_replay_eligible"] = False
        blocks.append(value)
    return {"version": version, "blocks": blocks}


def _validate_canonical_size(envelope: ThinkingEnvelope) -> None:
    total = 0
    for chunk in _CANONICAL_ENCODER.iterencode(_envelope_value(envelope)):
        total += len(chunk.encode("utf-8"))
        if total > MAX_THINKING_ENVELOPE_BYTES:
            _fail("envelope size")


def _parse_value(value: object) -> ThinkingEnvelope:
    if type(value) is not str:
        _fail("JSON text")
    raw = cast(str, value)
    item = _exact_mapping(_strict_json_loads(raw), _TOP_LEVEL_KEYS)
    if (
        type(item["version"]) is not int
        or item["version"] not in SUPPORTED_THINKING_ENVELOPE_VERSIONS
    ):
        _fail("version")
    if type(item["blocks"]) is not list:
        _fail("blocks")
    blocks = tuple(
        _parse_block(block, version=cast(int, item["version"]))
        for block in cast(list[object], item["blocks"])
    )
    envelope = ThinkingEnvelope(blocks=blocks)
    _validate_canonical_size(envelope)
    return envelope


def parse_thinking_blocks_json(value: object) -> ThinkingEnvelope:
    """Strictly parse a supported canonical V1 or V2 JSON envelope."""
    try:
        return _parse_value(value)
    except ThinkingEnvelopeValidationError:
        raise
    except _InvalidThinking as error:
        raise ThinkingEnvelopeValidationError(
            _INVALID_MESSAGE.format(rule=error)
        ) from None
    except Exception:
        raise ThinkingEnvelopeValidationError(
            _INVALID_MESSAGE.format(rule="JSON syntax")
        ) from None


def read_thinking_blocks_json(value: object) -> ThinkingEnvelopeRead:
    """Read durable data, preserving an unsupported version as opaque JSON."""
    if value is None:
        return ThinkingEnvelopeRead()
    if type(value) is not str:
        return ThinkingEnvelopeRead(warning=_MALFORMED_WARNING.format(rule="JSON text"))
    raw = cast(str, value)
    try:
        decoded = _strict_json_loads(raw)
        if (
            type(decoded) is dict
            and type(decoded.get("version")) is int
            and decoded["version"] not in SUPPORTED_THINKING_ENVELOPE_VERSIONS
        ):
            if len(raw.encode("utf-8")) > MAX_THINKING_ENVELOPE_BYTES:
                return ThinkingEnvelopeRead(
                    generation_blocked=True,
                    warning=_MALFORMED_WARNING.format(rule="envelope size"),
                )
            canonical = _CANONICAL_ENCODER.encode(decoded)
            if len(canonical.encode("utf-8")) > MAX_THINKING_ENVELOPE_BYTES:
                return ThinkingEnvelopeRead(
                    generation_blocked=True,
                    warning=_MALFORMED_WARNING.format(rule="envelope size"),
                )
            return ThinkingEnvelopeRead(opaque_json=raw, warning=_UNSUPPORTED_WARNING)
        return ThinkingEnvelopeRead(envelope=_parse_value(raw))
    except _InvalidThinking as error:
        return ThinkingEnvelopeRead(warning=_MALFORMED_WARNING.format(rule=error))
    except Exception:
        return ThinkingEnvelopeRead(
            warning=_MALFORMED_WARNING.format(rule="JSON syntax")
        )


def canonical_json_text_bytes(text: str) -> int:
    """Exact canonical-JSON byte contribution of ``text`` inside a string.

    task-33081 (Qodo round): the incremental thinking-append path must
    measure what the canonical encoder will actually emit -- control
    characters expand six-fold under ``\\uXXXX`` escaping -- so envelope
    growth is tracked without serializing the whole envelope per delta.
    """
    if not text:
        return 0
    return max(len(_CANONICAL_ENCODER.encode(text).encode("utf-8")) - 2, 0)


def dump_thinking_blocks_json(envelope: ThinkingEnvelope | None) -> str | None:
    """Serialize a valid envelope using deterministic canonical JSON."""
    if envelope is None:
        return None
    try:
        validated = _parse_value(_CANONICAL_ENCODER.encode(_envelope_value(envelope)))
        return _CANONICAL_ENCODER.encode(_envelope_value(validated))
    except _InvalidThinking as error:
        raise ThinkingEnvelopeValidationError(
            _INVALID_MESSAGE.format(rule=error)
        ) from None
    except Exception:
        raise ThinkingEnvelopeValidationError(
            _INVALID_MESSAGE.format(rule="envelope")
        ) from None


def thinking_envelope_to_exchange(raw_json: object) -> dict[str, object] | None:
    """Project durable canonical V1 JSON into a structured exchange object."""
    if raw_json is None:
        return None
    result = read_thinking_blocks_json(raw_json)
    if result.opaque_json is not None:
        raise ThinkingEnvelopeVersionError(
            "Upgrade Chatbook before exporting this conversation's thinking data."
        )
    if result.envelope is None:
        raise ThinkingEnvelopeValidationError(_INVALID_MESSAGE.format(rule="envelope"))
    canonical = dump_thinking_blocks_json(result.envelope)
    return cast(dict[str, object], json.loads(canonical or "null"))


def thinking_exchange_to_json(value: object) -> str:
    """Validate a structured exchange object and return canonical V1 JSON."""
    try:
        raw = _CANONICAL_ENCODER.encode(value)
    except Exception:
        raise ThinkingEnvelopeValidationError(
            _INVALID_MESSAGE.format(rule="envelope")
        ) from None
    return dump_thinking_blocks_json(parse_thinking_blocks_json(raw)) or ""


def preflight_thinking_history_policy(
    value: object,
) -> tuple[ThinkingHistoryPolicy, str | None]:
    """Validate imported raw policy and normalize bounded unknown strings."""
    if value is None:
        return "auto", None
    if (
        type(value) is not str
        or len(cast(str, value)) > MAX_THINKING_HISTORY_POLICY_CHARS
    ):
        raise ValueError("Invalid thinking history policy.")
    normalized = normalize_thinking_history_policy(value)
    warning = None if normalized == value else UNKNOWN_THINKING_HISTORY_POLICY_WARNING
    return normalized, warning


def normalize_thinking_history_policy(value: object) -> ThinkingHistoryPolicy:
    """Normalize nullable durable preference values without raising."""
    if value is None or value == "":
        return "auto"
    if type(value) is str and value in {"auto", "include", "exclude"}:
        return cast(ThinkingHistoryPolicy, value)
    return "auto"
