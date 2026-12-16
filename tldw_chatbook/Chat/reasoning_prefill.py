"""Pure native reasoning values, strict metadata ownership, and capability checks.

No target is qualified here. Consumers derive destination identity and route
external input through the content-free factory before storing or dispatching it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tldw_chatbook.Utils.input_validation import validate_text_input

PREFILL_MAX_CHARS = 4000
PREFILL_METADATA_KEY = "reasoning_prefill"


class PrefillValidationError(ValueError):
    """Content-free rejection of authored reasoning or its stored representation."""


class PrefillUnsupportedError(ValueError):
    """The exact native execution combination has not been established."""


class PrefillValue(BaseModel):
    """Immutable literal user input; repr deliberately excludes its body."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", hide_input_in_errors=True
    )
    text: str = Field(repr=False)
    enabled: bool = True

    @field_validator("text")
    @classmethod
    def _checked_text(cls, text: str) -> str:
        if not text.strip() or len(text) > PREFILL_MAX_CHARS:
            raise ValueError("Reasoning prefill is invalid.")
        if any(
            (ord(char) < 32 and char not in "\t\r\n")
            or 127 <= ord(char) <= 159
            or 0xD800 <= ord(char) <= 0xDFFF
            for char in text
        ):
            raise ValueError("Reasoning prefill is invalid.")
        if not validate_text_input(text, max_length=PREFILL_MAX_CHARS, allow_html=True):
            raise ValueError("Reasoning prefill is invalid.")
        return text


def make_prefill_value(text: object, enabled: object = True) -> PrefillValue:
    """Validate external input without exposing Pydantic inputs or error chains."""
    try:
        return PrefillValue(text=text, enabled=enabled)
    except ValidationError:
        pass
    raise PrefillValidationError("Reasoning prefill is invalid.")


@dataclass(frozen=True)
class PrefillRead:
    """A readable classification; only valid metadata carries an authored value."""

    status: Literal["absent", "valid", "invalid", "unknown"]
    value: PrefillValue | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (
            self.status not in ("absent", "valid", "invalid", "unknown")
            or ((self.status == "valid") != isinstance(self.value, PrefillValue))
            or (self.status != "valid" and self.value is not None)
        ):
            raise PrefillValidationError("Reasoning prefill is invalid.")


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate metadata key.")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise ValueError("Nonfinite metadata number.")


def _check_json_types(value: object) -> None:
    if type(value) in (str, bool, int, type(None)):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _check_json_types(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _check_json_types(item)
        return
    raise TypeError("Invalid metadata type.")


def _outer_metadata(raw: object) -> dict:
    if raw is None:
        return {}
    if type(raw) is dict:
        _check_json_types(raw)
        raw = json.dumps(raw, allow_nan=False)
    if type(raw) is not str:
        raise TypeError("Metadata object required.")
    parsed = json.loads(
        raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )
    if type(parsed) is not dict:
        raise TypeError("Metadata object required.")
    _check_json_types(parsed)
    return parsed


def _read_owned(metadata: dict) -> PrefillRead:
    if PREFILL_METADATA_KEY not in metadata:
        return PrefillRead("absent")
    owned = metadata[PREFILL_METADATA_KEY]
    if type(owned) is not dict or type(owned.get("version")) is not int:
        return PrefillRead("invalid")
    if owned["version"] != 1:
        return PrefillRead("unknown")
    if set(owned) != {"version", "text", "enabled"}:
        return PrefillRead("invalid")
    return PrefillRead("valid", make_prefill_value(owned["text"], owned["enabled"]))


def read_prefill_metadata(raw: object) -> PrefillRead:
    """Classify conversation metadata without recovering by losing its contents."""
    try:
        return _read_owned(_outer_metadata(raw))
    except (ValueError, TypeError, RecursionError, OverflowError):
        return PrefillRead("invalid")


def _checked_metadata(raw: object, *, reset: bool = False) -> dict:
    try:
        parsed = _outer_metadata(raw)
        if reset or _read_owned(parsed).status in ("absent", "valid"):
            return parsed
    except (ValueError, TypeError, RecursionError, OverflowError):
        pass
    raise PrefillValidationError("Reasoning prefill metadata is invalid.")


def merge_prefill_metadata(raw: object, value: PrefillValue | None) -> str:
    """Replace only the owned key, refusing implicit repair of invalid metadata."""
    parsed = _checked_metadata(raw)
    if value is None:
        parsed.pop(PREFILL_METADATA_KEY, None)
    else:
        if not isinstance(value, PrefillValue):
            raise PrefillValidationError("Reasoning prefill is invalid.")
        checked = make_prefill_value(value.text, value.enabled)
        parsed[PREFILL_METADATA_KEY] = {
            "version": 1,
            "text": checked.text,
            "enabled": checked.enabled,
        }
    return json.dumps(parsed, ensure_ascii=True, allow_nan=False)


def validate_prefill_exchange(raw: object) -> None:
    """Reject invalid or unknown incoming metadata before any caller mutation."""
    _checked_metadata(raw)


def reset_prefill_metadata(raw: object) -> str:
    """Explicitly remove the owned key only when the outer object is readable."""
    parsed = _checked_metadata(raw, reset=True)
    parsed.pop(PREFILL_METADATA_KEY, None)
    return json.dumps(parsed, ensure_ascii=True, allow_nan=False)


@dataclass(frozen=True)
class PrefillSnapshot:
    """One accepted submission's exact input, independent of later slot edits."""

    submission_id: str
    value: PrefillValue = field(repr=False)
    source: Literal["next_send", "pinned"]
    revision: int


@dataclass(frozen=True)
class PrefillTarget:
    """Exact already-derived destination and execution combination."""

    provider: str
    api_mode: str
    endpoint_key: str
    model: str
    thinking_enabled: bool | None
    tools_enabled: bool
    response_prefill: bool
    server_version: str | None = None
    template_sha256: str | None = None
    served_model_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            self.thinking_enabled is not None
            and type(self.thinking_enabled) is not bool
            or type(self.tools_enabled) is not bool
            or type(self.response_prefill) is not bool
        ):
            raise PrefillValidationError("Reasoning prefill target is invalid.")


@dataclass(frozen=True)
class PrefillCapability:
    """Evidence about one target; a provider name never implies native support."""

    target: PrefillTarget
    status: Literal["supported", "unsupported", "unverified"]
    reason_code: str
    wire_format: str | None
    echo: Literal["suffix", "full"] | None
    supports_tools: bool
    supports_response_prefill: bool
    evidence_ref: str | None
    echo_prefix_rule: Literal["literal", "strip_leading_ascii_whitespace"] = "literal"

    def __post_init__(self) -> None:
        valid = (
            type(self.supports_tools) is bool
            and type(self.supports_response_prefill) is bool
            and self.status in ("supported", "unsupported", "unverified")
            and self.echo in (None, "suffix", "full")
            and self.echo_prefix_rule in ("literal", "strip_leading_ascii_whitespace")
        )
        if self.status == "supported":
            valid = valid and all(
                isinstance(value, str) and value.strip()
                for value in (self.wire_format, self.echo, self.evidence_ref)
            )
        if not valid:
            raise PrefillValidationError("Reasoning prefill capability is invalid.")


def require_native_prefill(
    target: PrefillTarget, capability: PrefillCapability
) -> None:
    """Fail closed unless evidence matches every requested native dimension."""
    if (
        capability.target != target
        or capability.status != "supported"
        or target.thinking_enabled is False
        or (target.tools_enabled and not capability.supports_tools)
        or (target.response_prefill and not capability.supports_response_prefill)
    ):
        raise PrefillUnsupportedError(
            "Native reasoning prefill is unavailable for this target."
        )
