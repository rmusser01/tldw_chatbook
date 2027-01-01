"""Mandatory, content-free-failure credential filtering for trace storage."""

from __future__ import annotations

import base64
import hashlib
import math
import re
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from urllib.parse import SplitResult, urlsplit, urlunsplit

from tldw_chatbook.Backup_Recovery.limits import _TraceReadLimit
from tldw_chatbook.Backup_Recovery.models import _TraceReadBudget
from tldw_chatbook.Utils.log_sanitizer import (
    REDACTION_MARKER,
    sanitize_trace_credentials_v1,
    sanitize_trace_credentials_v2,
    sanitize_trace_credentials_v3,
    trace_credential_key_spans,
)

#: TASK-41133: new traces are stored under v3 (TASK-39123 made it v2). Stored
#: v1 and v2 policies keep their tag and still read; every read, export and
#: share re-applies the current masks.
CREDENTIAL_FILTER_VERSION = "credentials-v3"
#: Rule for adding a version: each newer projection must mask everything the
#: older ones do, and be idempotent (v2 = v1 + bare underscore keys, v3 = v2 +
#: ``whsec_``/``gsk_``). Only then does
#: ``ConsoleTraceService._durable_reference_matches``, which retries a
#: surface-prefix match under every readable version, accept nothing new; and
#: ``trace_policies_agree`` / the re-mask on read rely on the same rule. A new
#: version also needs its keys in ``trace_credential_key_spans`` and its own
#: legacy policy id (``console_trace_legacy._LEGACY_POLICY_IDS``).
_CREDENTIAL_PROJECTIONS = {
    "credentials-v1": sanitize_trace_credentials_v1,
    "credentials-v2": sanitize_trace_credentials_v2,
    CREDENTIAL_FILTER_VERSION: sanitize_trace_credentials_v3,
}
#: Every credential filter version a stored trace policy can be read under.
READABLE_CREDENTIAL_FILTER_VERSIONS = frozenset(_CREDENTIAL_PROJECTIONS)


def trace_policies_agree(left: object, right: object) -> bool:
    """Whether two frozen trace policies disclose alike (TASK-39123).

    PII settings must match exactly. Credential versions agree when equal,
    or when both are readable: every read re-applies the current masks, so
    a turn stored under an older version continues under the current one
    (owner decision 2026-11-06).

    Args:
        left: A ``FrozenTracePolicy``.
        right: Another ``FrozenTracePolicy``.

    Returns:
        True when one may continue the other's surface.
    """
    versions = {left.credential_filter_version, right.credential_filter_version}
    return (
        left.pii_redaction_enabled == right.pii_redaction_enabled
        and left.pii_ruleset_revision_id == right.pii_ruleset_revision_id
        and (len(versions) == 1 or versions <= READABLE_CREDENTIAL_FILTER_VERSIONS)
    )


CREDENTIAL_SANITIZER_UNAVAILABLE = "credential_sanitizer_unavailable"
DEFAULT_CREDENTIAL_MAX_NODES = 100_000
DEFAULT_CREDENTIAL_MAX_DEPTH = 64
DEFAULT_CREDENTIAL_MAX_TEXT_CODEPOINTS = 1_000_000
DEFAULT_CREDENTIAL_MAX_KNOWN_VALUES = 256
PII_DETECTOR_VERSION = "builtin-pii-v1"
BUILTIN_PII_RULESET_VERSION = "builtin-pii-rules-v1"
# Opaque provenance identity for the immutable built-in v1 ruleset. This is
# intentionally not derived from detector source or matched content.
BUILTIN_PII_RULESET_REVISION_ID = "8c312a6d-17d4-4f24-a806-3a990e160550"
PII_DETECTOR_UNAVAILABLE = "pii_detector_unavailable"
DEFAULT_PII_MAX_TEXT_CODEPOINTS = 1_000_000
DEFAULT_PII_MAX_MATCHES = 10_000
PII_OMISSION_MARKER = "[PII omitted]"
_OMITTED_TEXT = "[credential omitted]"
_CREDENTIAL_KEY_SCOPE = hashlib.blake2b(b"credential-key", digest_size=32).digest()
_CREDENTIAL_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "auth_token",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "passphrase",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "token",
    }
)
_SECRET_TEXT = re.compile(
    r"(?i)(?:authorization\s*:\s*\S+(?:\s+\S+)?|bearer\s+\S+|"
    r"(?:set-)?cookie\s*:\s*\S+(?:\s*;[^\r\n]*)?|"
    r"sk-(?:live-)?[a-z0-9_-]{8,}|"
    r"(?:api[_-]?key|token|password|secret)\s*[=:]\s*\S+)"
)
_PRIVATE_KEY_TEXT = re.compile(r"-----BEGIN(?: [A-Z0-9]+)* PRIVATE KEY-----")
_URL_TEXT = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s<>\"']+")
#: A string that is one base64 picture and nothing else (TASK-63733). The types
#: are listed because any other word there is text a person can read.
_PICTURE_URL = re.compile(
    r"data:image/(?:png|jpe?g|gif|webp|bmp|tiff|hei[cf]);base64,"
    r"[A-Za-z0-9+/]+={0,2}"
)
#: How the file of each of those types starts. A file named ``.png`` may hold a
#: JPEG, so any of them will do. ``_is_picture_url`` knows WebP, HEIC and BMP.
_PICTURE_STARTS = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"II*\x00",
    b"MM\x00*",
    b"II+\x00",
    b"MM\x00+",
)
#: The base64 length of the largest attachment (``MAX_ATTACHMENT_BYTES``) and
#: its header: a longer string was not attached as a picture.
_PICTURE_URL_MAX_CODEPOINTS = 139_810_200

_BUILTIN_PII_RULES = (
    (
        "builtin-email",
        "email",
        re.compile(
            r"(?i)(?<![\w.+-])[a-z0-9.!#$%&'*+/=?^_`{|}~-]+@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)+"
        ),
    ),
    (
        "builtin-ssn",
        "government_id",
        re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"),
    ),
    (
        "builtin-phone",
        "phone",
        re.compile(r"(?<!\w)\+?\d(?:[\d .()-]{6,}\d)(?!\w)"),
    ),
    (
        "builtin-ipv4",
        "network_address",
        re.compile(
            r"(?<![\d.])(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\."
            r"(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}(?![\d.])"
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class CredentialSanitizationResult:
    """Sanitized value or a content-free unavailable marker."""

    available: bool
    value: object | None = field(repr=False)
    omission_reason_code: str | None
    redacted: bool = False
    detector_version: str = CREDENTIAL_FILTER_VERSION


@dataclass(frozen=True, slots=True)
class PIIRedactionSpan:
    """Content-free Unicode-codepoint range produced by one PII rule."""

    start_codepoint: int
    end_codepoint: int
    category: str
    rule_id: str
    detector_version: str = PII_DETECTOR_VERSION

    def __post_init__(self) -> None:
        if (
            type(self.start_codepoint) is not int
            or type(self.end_codepoint) is not int
            or self.start_codepoint < 0
            or self.end_codepoint <= self.start_codepoint
        ):
            raise ValueError("codepoint_range")
        if not all(
            type(value) is str and 0 < len(value) <= 128
            for value in (self.category, self.rule_id, self.detector_version)
        ):
            raise ValueError("span_metadata")


@dataclass(frozen=True, slots=True)
class PIIDetectionResult:
    """PII spans or a content-free fail-closed detector outcome."""

    available: bool
    spans: tuple[PIIRedactionSpan, ...]
    omission_reason_code: str | None
    detector_version: str = PII_DETECTOR_VERSION


@dataclass(frozen=True, slots=True)
class PIIFieldRedaction:
    """One content-free PII span located within a structured value."""

    field_path: str
    span: PIIRedactionSpan


@dataclass(frozen=True, slots=True)
class PIIValueRedactionResult:
    """Irreversibly masked value plus content-free provenance spans."""

    available: bool
    value: object | None = field(repr=False)
    field_redactions: tuple[PIIFieldRedaction, ...]
    omission_reason_code: str | None
    detector_version: str = PII_DETECTOR_VERSION


def merge_pii_spans(
    spans: Sequence[PIIRedactionSpan],
) -> tuple[PIIRedactionSpan, ...]:
    """Sort and union overlapping PII spans without retaining matched text.

    Args:
        spans: Content-free detector ranges to normalize.

    Returns:
        Deterministically ordered, non-overlapping ranges. Overlap between
        categories is represented as ``mixed``.

    Raises:
        TypeError: If any item is not a :class:`PIIRedactionSpan`.
        ValueError: If merged provenance cannot satisfy span metadata bounds.
    """

    normalized = tuple(spans)
    if any(not isinstance(span, PIIRedactionSpan) for span in normalized):
        raise TypeError("spans")
    if not normalized:
        return ()
    ordered = sorted(
        normalized,
        key=lambda span: (
            span.start_codepoint,
            span.end_codepoint,
            span.category,
            span.rule_id,
            span.detector_version,
        ),
    )
    groups: list[list[PIIRedactionSpan]] = [[ordered[0]]]
    group_end = ordered[0].end_codepoint
    for span in ordered[1:]:
        if span.start_codepoint < group_end:
            groups[-1].append(span)
            group_end = max(group_end, span.end_codepoint)
        else:
            groups.append([span])
            group_end = span.end_codepoint
    result: list[PIIRedactionSpan] = []
    for group in groups:
        categories = sorted({span.category for span in group})
        rule_ids = sorted({span.rule_id for span in group})
        detector_versions = sorted({span.detector_version for span in group})
        result.append(
            PIIRedactionSpan(
                min(span.start_codepoint for span in group),
                max(span.end_codepoint for span in group),
                categories[0] if len(categories) == 1 else "mixed",
                "+".join(rule_ids),
                "+".join(detector_versions),
            )
        )
    return tuple(result)


def apply_pii_mask(
    value: str,
    spans: Sequence[PIIRedactionSpan],
    *,
    marker: str = PII_OMISSION_MARKER,
    _read_budget: _TraceReadBudget | None = None,
) -> str:
    """Return a masked projection while leaving the source string unchanged.

    Args:
        value: Original string indexed by Unicode codepoint offsets.
        spans: Content-free ranges to replace.
        marker: Non-empty replacement text used for every merged range.

    Returns:
        A new string with each merged range replaced by ``marker``.

    Raises:
        TypeError: If ``value`` or ``marker`` is not a valid string.
        ValueError: If a range extends beyond ``value`` or has invalid metadata.
    """

    if type(value) is not str or type(marker) is not str or not marker:
        raise TypeError("mask_input")
    if _read_budget is not None:
        _read_budget.value(value, text_copies=2)
        _read_budget.reserve((256 + 8 * len(marker)) * len(spans))
    merged = merge_pii_spans(spans)
    if any(span.end_codepoint > len(value) for span in merged):
        raise ValueError("codepoint_range")
    parts: list[str] = []
    cursor = 0
    for span in merged:
        parts.append(value[cursor : span.start_codepoint])
        parts.append(marker)
        cursor = span.end_codepoint
    parts.append(value[cursor:])
    return "".join(parts)


class BuiltInPIIDetector:
    """Deterministic bounded built-in PII detector for trace masking."""

    __slots__ = ("_max_matches", "_max_text_codepoints")

    def __init__(
        self,
        *,
        max_text_codepoints: int = DEFAULT_PII_MAX_TEXT_CODEPOINTS,
        max_matches: int = DEFAULT_PII_MAX_MATCHES,
    ) -> None:
        """Create a detector with structural work limits.

        Args:
            max_text_codepoints: Maximum code points inspected per field.
            max_matches: Maximum candidate matches accepted per field.

        Raises:
            ValueError: If either bound is not a positive integer.
        """

        for value, name in (
            (max_text_codepoints, "max_text_codepoints"),
            (max_matches, "max_matches"),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(name)
        self._max_text_codepoints = max_text_codepoints
        self._max_matches = max_matches

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def detect(self, value: str) -> PIIDetectionResult:
        """Return deterministic merged spans or a content-free failure.

        Args:
            value: Text to inspect under this detector's work limits.

        Returns:
            Merged spans when detection succeeds, otherwise a content-free
            unavailable result. Source text and matches are never retained.
        """

        if type(value) is str and _is_picture_url(value):
            # There is no text in it, only digits that can look like a number.
            return PIIDetectionResult(
                available=True, spans=(), omission_reason_code=None
            )
        try:
            if type(value) is not str or len(value) > self._max_text_codepoints:
                raise ValueError("work_limit")
            candidates: list[PIIRedactionSpan] = []
            for rule_id, category, pattern in _BUILTIN_PII_RULES:
                if rule_id == "builtin-email" and "@" not in value:
                    # Its time grows with the square of an unbroken run: three
                    # minutes for 700 KB of base64 (TASK-63733).
                    continue
                for match in pattern.finditer(value):
                    candidates.append(
                        PIIRedactionSpan(
                            match.start(),
                            match.end(),
                            category,
                            rule_id,
                        )
                    )
                    if len(candidates) > self._max_matches:
                        raise ValueError("work_limit")
            spans = merge_pii_spans(candidates)
        except Exception:  # noqa: BLE001 - failures must not retain source content
            return PIIDetectionResult(
                available=False,
                spans=(),
                omission_reason_code=PII_DETECTOR_UNAVAILABLE,
            )
        return PIIDetectionResult(
            available=True,
            spans=spans,
            omission_reason_code=None,
        )


def _is_picture_url(value: str) -> bool:
    """Whether ``value`` is the data URL of one picture and nothing else.

    Any words fit the base64 alphabet, so the decoded start must be a picture's.
    """
    if len(value) > _PICTURE_URL_MAX_CODEPOINTS or not _PICTURE_URL.fullmatch(value):
        return False
    start = value.index(",") + 1
    if (len(value) - start) % 4:
        return False
    head = base64.b64decode(value[start : start + 16])
    return (
        head.startswith(_PICTURE_STARTS)
        or (head[:4] == b"RIFF" and head[8:] == b"WEBP")
        or head[4:8] == b"ftyp"
        or (head[:2] == b"BM" and head[6:10] == bytes(4))
    )


def without_pictures(value: object) -> object:
    """Return ``value`` with every base64 picture replaced by an empty string.

    Args:
        value: JSON-like value to copy.

    Returns:
        A copy whose field paths are those of ``value``.

    Raises:
        ValueError: If ``value`` is cyclic, too deep or too large to copy.
    """
    nodes = 0

    def visit(item: object, depth: int) -> object:
        nonlocal nodes
        nodes += 1
        if nodes > DEFAULT_CREDENTIAL_MAX_NODES or depth > DEFAULT_CREDENTIAL_MAX_DEPTH:
            raise ValueError("work_limit")
        if type(item) is str:
            return "" if _is_picture_url(item) else item
        if isinstance(item, Mapping):
            return {key: visit(child, depth + 1) for key, child in item.items()}
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            return [visit(child, depth + 1) for child in item]
        return item

    return visit(value, 0)


def redact_pii_value(
    value: object,
    *,
    detector: BuiltInPIIDetector | None = None,
    additional_field_redactions: Sequence[PIIFieldRedaction] = (),
    max_nodes: int = DEFAULT_CREDENTIAL_MAX_NODES,
    max_depth: int = DEFAULT_CREDENTIAL_MAX_DEPTH,
    max_total_spans: int = DEFAULT_PII_MAX_MATCHES,
) -> PIIValueRedactionResult:
    """Mask all strings in a bounded JSON-like provider-only value.

    Structured paths use mapping ordinals instead of raw keys so a PII-bearing
    user-authored key can never be copied into mask metadata.

    Args:
        value: JSON-like provider-only value to mask without mutation.
        detector: Optional bounded detector; the built-in detector is the default.
        additional_field_redactions: Precomputed content-free ranges to merge
            with built-in detections at their structured field paths.
        max_nodes: Maximum aggregate structured nodes inspected.
        max_depth: Maximum recursive container depth inspected.
        max_total_spans: Maximum aggregate ranges retained in metadata.

    Returns:
        The masked value and content-free field ranges, or a content-free
        unavailable result when any component cannot be processed safely.

    Raises:
        ValueError: If a supplied structural work limit is not positive.
    """

    active_detector = detector or BuiltInPIIDetector()
    for limit, name in (
        (max_nodes, "max_nodes"),
        (max_depth, "max_depth"),
        (max_total_spans, "max_total_spans"),
    ):
        if type(limit) is not int or limit <= 0:
            raise ValueError(name)
    additional = tuple(additional_field_redactions)
    if any(not isinstance(item, PIIFieldRedaction) for item in additional):
        raise TypeError("additional_field_redactions")
    additional_by_path: dict[str, list[PIIRedactionSpan]] = {}
    for item in additional:
        additional_by_path.setdefault(item.field_path, []).append(item.span)
    used_additional_paths: set[str] = set()
    field_redactions: list[PIIFieldRedaction] = []
    budget = [0]
    active: set[int] = set()

    def mask_text(item: str, *, path: str) -> str:
        detection = active_detector.detect(item)
        if not detection.available:
            raise ValueError("detector_unavailable")
        custom_spans = additional_by_path.get(path, ())
        if custom_spans:
            used_additional_paths.add(path)
        spans = merge_pii_spans((*detection.spans, *custom_spans))
        if len(field_redactions) + len(spans) > max_total_spans:
            raise ValueError("work_limit")
        field_redactions.extend(PIIFieldRedaction(path, span) for span in spans)
        return apply_pii_mask(item, spans)

    def visit(item: object, *, path: str, depth: int) -> object:
        if depth > max_depth:
            raise ValueError("work_limit")
        budget[0] += 1
        if budget[0] > max_nodes:
            raise ValueError("work_limit")
        if item is None or type(item) in {bool, int}:
            return item
        if type(item) is float:
            if not math.isfinite(item):
                raise ValueError("unsupported")
            return item
        if type(item) is str:
            return mask_text(item, path=path)
        if isinstance(item, Mapping):
            identity = id(item)
            if identity in active:
                raise ValueError("recursive")
            active.add(identity)
            try:
                if any(type(key) is not str for key in item):
                    raise TypeError("unsupported")
                ordered = sorted(item.items(), key=lambda pair: pair[0])
                result: dict[str, object] = {}
                for ordinal, (key, child) in enumerate(ordered):
                    key_path = f"{path}/@{ordinal}#key"
                    masked_key = mask_text(key, path=key_path)
                    if masked_key in result:
                        raise ValueError("masked key collision")
                    result[masked_key] = visit(
                        child,
                        path=f"{path}/@{ordinal}",
                        depth=depth + 1,
                    )
                return result
            finally:
                active.remove(identity)
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            identity = id(item)
            if identity in active:
                raise ValueError("recursive")
            active.add(identity)
            try:
                return [
                    visit(child, path=f"{path}/{index}", depth=depth + 1)
                    for index, child in enumerate(item)
                ]
            finally:
                active.remove(identity)
        raise TypeError("unsupported")

    try:
        masked = visit(value, path="$", depth=0)
        if used_additional_paths != set(additional_by_path):
            raise ValueError("additional_mask_source_mismatch")
    except Exception:  # noqa: BLE001 - failures must not retain source content
        return PIIValueRedactionResult(
            available=False,
            value=None,
            field_redactions=(),
            omission_reason_code=PII_DETECTOR_UNAVAILABLE,
        )
    return PIIValueRedactionResult(
        available=True,
        value=masked,
        field_redactions=tuple(field_redactions),
        omission_reason_code=None,
    )


def _widen_over_newer_keys(
    text: str,
    spans: Sequence[PIIRedactionSpan],
    _read_budget: _TraceReadBudget | None,
) -> tuple[PIIRedactionSpan, ...]:
    """Widen each span that cuts a key only a newer projection masks."""
    reserve_span = None
    if _read_budget is not None:
        _read_budget.container(2 * len(spans) + 3)
        reserve_span = partial(_read_budget.container, 4)
    keys = trace_credential_key_spans(text, reserve_span=reserve_span)
    widened = []
    for span in spans:
        start, end = span.start_codepoint, span.end_codepoint
        for key_start, key_end in keys:
            if key_start < end and start < key_end:
                start, end = min(start, key_start), max(end, key_end)
        if _read_budget is not None:
            _read_budget.value(span)
        widened.append(replace(span, start_codepoint=start, end_codepoint=end))
    return tuple(widened)


def apply_frozen_pii_masks(
    value: object,
    field_masks: Mapping[str, Sequence[PIIRedactionSpan]],
    *,
    widen_over_newer_keys: bool = False,
    _read_budget: _TraceReadBudget | None = None,
) -> object:
    """Apply persisted masks to a fresh projection without rerunning detection.

    Args:
        value: Fresh JSON-like projection of the original frozen source.
        field_masks: Content-free structured paths and immutable codepoint ranges.
        widen_over_newer_keys: For a stored older policy (TASK-39123,
            TASK-41133): a span that cuts a key the current projection masks
            is widened over the key, so the masks the caller applies next
            leave no fragment.

    Returns:
        A new projection with every persisted mask applied.

    Raises:
        TypeError: If the source structure contains unsupported mapping keys.
        ValueError: If paths, ranges, key collisions, or the source shape do
            not exactly match the frozen mask metadata.
    """

    if _read_budget is not None:
        _read_budget.value(field_masks)
        _read_budget.value(value)
    masks = {path: tuple(spans) for path, spans in field_masks.items()}
    if any(type(path) is not str or not path for path in masks):
        raise ValueError("field_path")
    used: set[str] = set()

    def visit(item: object, *, path: str) -> object:
        if _read_budget is not None:
            _read_budget.value(path)
        if type(item) is str:
            spans = masks.get(path)
            if spans is None:
                return item
            used.add(path)
            if widen_over_newer_keys:
                spans = _widen_over_newer_keys(item, spans, _read_budget)
            return apply_pii_mask(
                item,
                spans,
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            )
        if isinstance(item, Mapping):
            if any(type(key) is not str for key in item):
                raise TypeError("unsupported")
            ordered = sorted(item.items(), key=lambda pair: pair[0])
            result: dict[str, object] = {}
            for ordinal, (key, child) in enumerate(ordered):
                key_path = f"{path}/@{ordinal}#key"
                key_spans = masks.get(key_path)
                if key_spans is not None:
                    used.add(key_path)
                    if widen_over_newer_keys:
                        key_spans = _widen_over_newer_keys(key, key_spans, _read_budget)
                    masked_key = apply_pii_mask(
                        key,
                        key_spans,
                        **(
                            {"_read_budget": _read_budget}
                            if _read_budget is not None
                            else {}
                        ),
                    )
                else:
                    masked_key = key
                if masked_key in result:
                    raise ValueError("masked key collision")
                result[masked_key] = visit(child, path=f"{path}/@{ordinal}")
            return result
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            return [
                visit(child, path=f"{path}/{index}") for index, child in enumerate(item)
            ]
        return item

    projected = visit(value, path="$")
    if used != set(masks):
        raise ValueError("frozen_mask_source_mismatch")
    return projected


#: Sanitized strings by content digest (TASK-40608). Every provider request
#: re-sanitizes the whole conversation and tool list, twice, and all but the
#: newest strings are the ones the previous request already sanitized: 0.47
#: CPU-seconds in a four-request turn, growing with the conversation. The key
#: is a keyed-scope BLAKE2b-256 digest, never text. The value is ``None`` for
#: a string the filter left unchanged. For a string it changed, the value is
#: the filter's own output: the input with its credentials replaced, which is
#: what traces store, and which is still conversation text. Those outputs are
#: therefore bounded in size as well as in number (``_SANITIZED_TEXT_CHARS_MAX``,
#: ``_SANITIZED_RESULT_CHARS_MAX``) and in time: all of them are dropped once
#: the filter has gone ``_SANITIZED_OUTPUT_IDLE_SECONDS`` without storing or
#: serving one (``_drop_idle_outputs``), and at once by ``forget_sanitized_text``.
#:
#: Each entry also names the projection function that computed it, and is used
#: only by a caller holding that same function. The version string alone is
#: not enough: ``_CREDENTIAL_PROJECTIONS`` is a mutable table, and a result
#: computed while one version's entry pointed at a weaker filter must never be
#: served once it points at the real one (a test that replays a pre-upgrade
#: trace does exactly that; it kept a bare key unmasked before this rule).
_SANITIZED_TEXT_MAX = 8192
_SANITIZED_TEXT_MIN_LENGTH = 48
#: Code points of changed outputs the long table may hold in all (the oldest
#: entries go first), and the longest single output it remembers; a longer
#: one is filtered again on every request.
_SANITIZED_TEXT_CHARS_MAX = 4_000_000
_SANITIZED_RESULT_CHARS_MAX = 262_144
_sanitized_text: OrderedDict[bytes, tuple[object, str | None]] = OrderedDict()
#: Code points of the outputs now held in ``_sanitized_text``.
_sanitized_text_chars = 0
#: Strings shorter than ``_SANITIZED_TEXT_MIN_LENGTH``, in a table of their own
#: (TASK-40608, measured 2026-11-26). They were left out as cheap and never
#: repeated. A provider request's tool list is thousands of them (schema keys
#: and one-word values), filtered again for every request: 22,101 short strings
#: in a six-request turn at about 13 microseconds each, against about 2 to find
#: a remembered answer. Their own table, because a response stream's one-off
#: chunks must never push out the long strings above. Same rules for an entry.
#: Its outputs come from inputs under 48 code points, so the entry limit
#: bounds its size too.
_SANITIZED_SHORT_TEXT_MAX = 4096
_sanitized_short_text: OrderedDict[bytes, tuple[object, str | None]] = OrderedDict()
_sanitized_text_lock = threading.Lock()
_MISSING = object()
#: Whether ``forget_sanitized_text`` is registered to run when storage pauses.
_forgetting_on_pause = False
_STORAGE_ADMISSION = "tldw_chatbook.Backup_Recovery.storage_admission"
#: A remembered output is conversation text, so none is kept once the filter
#: has gone this long without storing or serving one. The outputs of a closed
#: session or a deleted conversation go this way, whichever code closed or
#: deleted it: no caller has to tell the filter. Thirty seconds spans the
#: requests of one turn and a short wait for an approval; the request after a
#: longer gap filters its changed strings once more (about 0.4 ms per 1,000
#: code points, measured 2026-11-28). While requests keep coming with no such
#: gap, only the size limits above apply. Strings the filter left unchanged
#: keep their entries: those are digests, not text. So do the answers to "is
#: this mapping key a credential name" (entries stored with no projection):
#: their value is a marker, and neither storing nor serving one counts as use.
_SANITIZED_OUTPUT_IDLE_SECONDS = 30.0
#: ``_monotonic()`` when an output was last stored or served.
_output_used = 0.0
#: The one timer that drops idle outputs; alive while any output is held.
_output_timer: threading.Timer | None = None
#: Counts the clears, so a result computed before one is not stored after it.
_memo_generation = 0
_monotonic = time.monotonic
_Timer = threading.Timer


def _text_digest(scope: bytes, value: str) -> bytes:
    return hashlib.blake2b(
        value.encode("utf-8", "surrogatepass"), digest_size=32, key=scope
    ).digest()


def _remembered(key: bytes, projection: object, *, short: bool = False) -> object:
    global _output_used
    table = _sanitized_short_text if short else _sanitized_text
    with _sanitized_text_lock:
        found = table.get(key)
        if found is None or found[0] is not projection:
            return _MISSING
        table.move_to_end(key)
        if found[1] is not None and projection is not None:
            _output_used = _monotonic()
        return found[1]


def _forget_on_pause() -> None:
    """Register the clear with a storage pause, once the storage layer is loaded.

    A backup or restore may replace the conversations the remembered outputs
    came from. Looked up, never imported: without the storage layer in the
    process there is no pause to hear about.
    """
    global _forgetting_on_pause
    storage = sys.modules.get(_STORAGE_ADMISSION)
    if storage is None:
        return
    with _sanitized_text_lock:
        if not _forgetting_on_pause:
            storage._pause_listeners.append(forget_sanitized_text)
            _forgetting_on_pause = True


def _start_output_timer(delay: float) -> None:
    """Start the timer that drops idle outputs. Called with the lock held."""
    global _output_timer
    timer = _Timer(max(delay, 0.0), lambda: _drop_idle_outputs(timer))
    timer.daemon = True
    timer.name = "trace-filter-memory"
    try:
        timer.start()
    except RuntimeError:
        # No thread can be started (the interpreter is going down). The next
        # stored output tries again.
        _output_timer = None
        return
    _output_timer = timer


def _drop_idle_outputs(timer: object) -> None:
    """Drop every remembered output once none was stored or served for the idle time.

    Run by ``timer``. A timer that a clear cancelled, or that another one has
    replaced, drops nothing. One that fires before the idle time is over
    starts its successor for the rest of it.
    """
    global _output_timer, _sanitized_text_chars
    with _sanitized_text_lock:
        if timer is not _output_timer:
            return
        _output_timer = None
        left = _output_used + _SANITIZED_OUTPUT_IDLE_SECONDS - _monotonic()
        if left > 0:
            _start_output_timer(left)
            return
        for table in (_sanitized_text, _sanitized_short_text):
            for key in [
                key
                for key, entry in table.items()
                if entry[1] is not None and entry[0] is not None
            ]:
                del table[key]
        _sanitized_text_chars = 0


def _remember(
    key: bytes,
    projection: object,
    result: str | None,
    *,
    began: int,
    short: bool = False,
) -> None:
    """Keep ``result``, computed since clear number ``began``. A clear made meanwhile wins."""
    global _sanitized_text_chars, _output_used
    if result is not None and len(result) > _SANITIZED_RESULT_CHARS_MAX:
        return
    if not _forgetting_on_pause:
        _forget_on_pause()
    table = _sanitized_short_text if short else _sanitized_text
    with _sanitized_text_lock:
        if began != _memo_generation:
            return
        previous = table.pop(key, None)
        table[key] = (projection, result)
        if result is not None and projection is not None:
            _output_used = _monotonic()
            # ``is_alive``: a timer does not survive a fork, and its thread
            # may have failed to start.
            if _output_timer is None or not _output_timer.is_alive():
                _start_output_timer(_SANITIZED_OUTPUT_IDLE_SECONDS)
        if short:
            while len(table) > _SANITIZED_SHORT_TEXT_MAX:
                table.popitem(last=False)
            return
        # The total is of outputs only (entries stored with a projection): a
        # key answer's marker is not text, and the idle drop keeps it.
        if previous is not None and previous[0] is not None and previous[1] is not None:
            _sanitized_text_chars -= len(previous[1])
        if projection is not None and result is not None:
            _sanitized_text_chars += len(result)
        while table and (
            len(table) > _SANITIZED_TEXT_MAX
            or _sanitized_text_chars > _SANITIZED_TEXT_CHARS_MAX
        ):
            _, (owner, dropped) = table.popitem(last=False)
            if owner is not None and dropped is not None:
                _sanitized_text_chars -= len(dropped)


def forget_sanitized_text() -> None:
    """Drop every remembered result at once.

    Called when a conversation is deleted through the conversation service
    and when storage pauses for a backup or restore: a remembered output is
    conversation text with its credentials replaced. Every other way a
    conversation goes away (a closed Console session, the Console's own
    delete, an import that replaces one) is covered by the idle rule alone
    (``_SANITIZED_OUTPUT_IDLE_SECONDS``). Tests that replace a projection
    call it too. A result being computed while this runs is not stored
    afterwards. The only cost is filtering the next request's strings once
    more.
    """
    global _sanitized_text_chars, _memo_generation, _output_timer
    with _sanitized_text_lock:
        _memo_generation += 1
        _sanitized_text.clear()
        _sanitized_short_text.clear()
        _sanitized_text_chars = 0
        timer, _output_timer = _output_timer, None
    if timer is not None:
        timer.cancel()


class CredentialSanitizer:
    """Remove recognized credentials without retaining findings or failures."""

    __slots__ = (
        "_known_credentials",
        "_max_depth",
        "_max_nodes",
        "_max_text_codepoints",
        "_memo_scopes",
        "_version",
    )

    def __init__(
        self,
        *,
        known_credentials: tuple[str, ...] = (),
        max_nodes: int = DEFAULT_CREDENTIAL_MAX_NODES,
        max_depth: int = DEFAULT_CREDENTIAL_MAX_DEPTH,
        max_text_codepoints: int = DEFAULT_CREDENTIAL_MAX_TEXT_CODEPOINTS,
        version: str = CREDENTIAL_FILTER_VERSION,
    ) -> None:
        """Create a bounded credential sanitizer.

        Args:
            known_credentials: Runtime credential values that must also be removed.
            max_nodes: Maximum aggregate container, key, and scalar nodes inspected.
            max_depth: Maximum recursive JSON-like value depth inspected.
            max_text_codepoints: Maximum code points inspected in any one string.
                Only a base64 picture may be longer; it is searched for the
                known values alone, and omitted whole if it holds one.
            version: Credential projection to apply. Only readers that compare
                with or index into a stored older policy's projection ask for
                an older version, and they re-apply the current masks
                afterwards (TASK-39123).

        Raises:
            ValueError: If a work limit or version is invalid, or known values
                exceed the bounded detector budget.
        """
        if version not in _CREDENTIAL_PROJECTIONS:
            raise ValueError("version")

        for limit, name in (
            (max_nodes, "max_nodes"),
            (max_depth, "max_depth"),
            (max_text_codepoints, "max_text_codepoints"),
        ):
            if type(limit) is not int or limit <= 0:
                raise ValueError(name)
        filtered_credentials = tuple(
            value for value in known_credentials if isinstance(value, str) and value
        )
        if len(filtered_credentials) > DEFAULT_CREDENTIAL_MAX_KNOWN_VALUES or any(
            len(value) > max_text_codepoints for value in filtered_credentials
        ):
            raise ValueError("known_credentials")
        self._known_credentials = filtered_credentials
        # One digest key per (version, known values, with or without known
        # values): results are only shared between sanitizers that would
        # compute the same thing, and the known values are not kept in a key.
        # Each part is length-prefixed, so no two lists of values spell the
        # same scope (("ab", "cd") against a single value with a separator).
        scope = hashlib.blake2b(digest_size=32)
        for part in (version, *filtered_credentials):
            encoded = part.encode("utf-8", "surrogatepass")
            scope.update(len(encoded).to_bytes(8, "big"))
            scope.update(encoded)
        without_known = hashlib.blake2b(
            b"text:" + version.encode("utf-8"), digest_size=32
        ).digest()
        self._memo_scopes = (without_known, scope.digest())
        self._max_nodes = max_nodes
        self._max_depth = max_depth
        self._max_text_codepoints = max_text_codepoints
        self._version = version

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    def sanitize(
        self, value: object, *, _read_budget: _TraceReadBudget | None = None
    ) -> CredentialSanitizationResult:
        """Return a sanitized JSON-like value, failing closed without content."""

        try:
            sanitized, redacted = self._sanitize(
                value,
                active=set(),
                budget=[0],
                depth=0,
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            )
        except _TraceReadLimit:
            if _read_budget is not None:
                raise
            return CredentialSanitizationResult(
                available=False,
                value=None,
                omission_reason_code=CREDENTIAL_SANITIZER_UNAVAILABLE,
            )
        except Exception:  # noqa: BLE001 - failure details may contain credentials
            return CredentialSanitizationResult(
                available=False,
                value=None,
                omission_reason_code=CREDENTIAL_SANITIZER_UNAVAILABLE,
                detector_version=self._version,
            )
        return CredentialSanitizationResult(
            available=True,
            value=sanitized,
            omission_reason_code=None,
            redacted=redacted,
            detector_version=self._version,
        )

    def _sanitize(
        self,
        value: object,
        *,
        active: set[int],
        budget: list[int],
        depth: int,
        _read_budget: _TraceReadBudget | None = None,
    ) -> tuple[object, bool]:
        if _read_budget is not None:
            _read_budget.container()
        if depth > self._max_depth:
            raise ValueError("work_limit")
        budget[0] += 1
        if budget[0] > self._max_nodes:
            raise ValueError("work_limit")
        if value is None or type(value) in {bool, int}:
            return value, False
        if type(value) is float:
            if not math.isfinite(value):
                raise ValueError("unsupported")
            return value, False
        if type(value) is str:
            if len(value) > self._max_text_codepoints and not (
                _is_picture_url(value)
            ):
                raise ValueError("work_limit")
            sanitized = self._sanitize_text(
                value,
                **({"_read_budget": _read_budget} if _read_budget is not None else {}),
            )
            return sanitized, sanitized != value
        if type(value) is bytes:
            raise TypeError("unsupported")
        if isinstance(value, Mapping):
            identity = id(value)
            if identity in active:
                raise ValueError("recursive")
            active.add(identity)
            try:
                result: dict[str, object] = {}
                redacted = False
                for key, item in value.items():
                    if type(key) is not str:
                        raise TypeError("unsupported")
                    budget[0] += 1
                    if budget[0] > self._max_nodes:
                        raise ValueError("work_limit")
                    if _read_budget is not None:
                        _read_budget.value(key, text_copies=4)
                    self._check_text(key)
                    if self._credential_key(key):
                        redacted = True
                        continue
                    if self._known_credential_key(key):
                        sanitized_key = _OMITTED_TEXT
                    else:
                        sanitized_key = self._sanitize_text(
                            key,
                            include_known=False,
                            **(
                                {"_read_budget": _read_budget}
                                if _read_budget is not None
                                else {}
                            ),
                        )
                    redacted = redacted or sanitized_key != key
                    if sanitized_key in result:
                        raise ValueError("sanitized key collision")
                    sanitized_item, item_redacted = self._sanitize(
                        item,
                        active=active,
                        budget=budget,
                        depth=depth + 1,
                        **(
                            {"_read_budget": _read_budget}
                            if _read_budget is not None
                            else {}
                        ),
                    )
                    redacted = redacted or item_redacted
                    result[sanitized_key] = sanitized_item
                return result, redacted
            finally:
                active.remove(identity)
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            identity = id(value)
            if identity in active:
                raise ValueError("recursive")
            active.add(identity)
            try:
                sequence_result: list[object] = []
                redacted = False
                for item in value:
                    sanitized_item, item_redacted = self._sanitize(
                        item,
                        active=active,
                        budget=budget,
                        depth=depth + 1,
                        **(
                            {"_read_budget": _read_budget}
                            if _read_budget is not None
                            else {}
                        ),
                    )
                    sequence_result.append(sanitized_item)
                    redacted = redacted or item_redacted
                return sequence_result, redacted
            finally:
                active.remove(identity)
        raise TypeError("unsupported")

    def _check_text(self, value: str) -> None:
        if len(value) > self._max_text_codepoints:
            raise ValueError("work_limit")

    @staticmethod
    def _credential_key(key: str) -> bool:
        if "://" in key:
            return False
        # Mapping keys are mostly one word: they go to the short table, by the
        # same length rule as text, and never push a long string out.
        short = len(key) < _SANITIZED_TEXT_MIN_LENGTH
        digest = _text_digest(_CREDENTIAL_KEY_SCOPE, key)
        began = _memo_generation
        found = _remembered(digest, None, short=short)
        if found is _MISSING:
            found = "key" if CredentialSanitizer._is_credential_key(key) else None
            _remember(digest, None, found, short=short, began=began)
        return found is not None

    @staticmethod
    def _is_credential_key(key: str) -> bool:
        normalized = re.sub(r"[^a-z0-9]+", "_", key.strip().lower()).strip("_")
        components = tuple(part for part in normalized.split("_") if part)
        for credential in _CREDENTIAL_KEYS:
            credential_components = tuple(credential.split("_"))
            width = len(credential_components)
            if any(
                components[index : index + width] == credential_components
                for index in range(len(components) - width + 1)
            ):
                return True
        return False

    def _known_credential_key(self, key: str) -> bool:
        return any(credential in key for credential in self._known_credentials)

    def _sanitize_text(
        self,
        value: str,
        *,
        include_known: bool = True,
        _read_budget: _TraceReadBudget | None = None,
    ) -> str:
        if _read_budget is not None:
            return self._sanitize_text_now(
                value, include_known=include_known, _read_budget=_read_budget
            )
        # Streamed chunks, schema keys and one-word fields have their own table.
        short = len(value) < _SANITIZED_TEXT_MIN_LENGTH
        digest = _text_digest(self._memo_scopes[include_known], value)
        # Read the projection once: the result is remembered for the function
        # that will compute it, and only that function's results are reused.
        projection = _CREDENTIAL_PROJECTIONS[self._version]
        began = _memo_generation
        found = _remembered(digest, projection, short=short)
        if found is _MISSING:
            result = self._sanitize_text_now(
                value, include_known=include_known, projection=projection
            )
            _remember(
                digest,
                projection,
                None if result == value else result,
                short=short,
                began=began,
            )
            return result
        return value if found is None else found  # type: ignore[return-value]

    def _sanitize_text_now(
        self,
        value: str,
        *,
        include_known: bool,
        projection: object = None,
        _read_budget: _TraceReadBudget | None = None,
    ) -> str:
        if projection is None:
            projection = _CREDENTIAL_PROJECTIONS[self._version]
        if len(value) > self._max_text_codepoints:
            # Only a base64 picture gets here (``_sanitize``). The patterns
            # below read text, and take about a second per megabyte of it.
            if _read_budget is not None:
                _read_budget.value(value)
            if include_known and self._known_credential_key(value):
                return _OMITTED_TEXT
            return value
        if _read_budget is not None:
            # Regex/URL intermediate copies and the fixed omission marker.
            _read_budget.value(value, text_copies=24)
        if _PRIVATE_KEY_TEXT.search(value):
            return _OMITTED_TEXT
        value = _URL_TEXT.sub(lambda match: self._sanitize_url(match.group()), value)
        if include_known:
            for credential in self._known_credentials:
                if _read_budget is not None:
                    _read_budget.reserve(4 * len(value) * len(_OMITTED_TEXT))
                value = value.replace(credential, _OMITTED_TEXT)
        if _SECRET_TEXT.search(value):
            value = _SECRET_TEXT.sub(_OMITTED_TEXT, value)
        return projection(value).replace(  # type: ignore[operator]
            REDACTION_MARKER, _OMITTED_TEXT
        )

    @staticmethod
    def _sanitize_url(value: str) -> str:
        try:
            parsed = urlsplit(value)
        except ValueError:
            parsed = SplitResult("", "", "", "", "")
        if parsed.scheme and parsed.netloc:
            hostname = parsed.hostname
            if hostname is None:
                return _OMITTED_TEXT
            host = f"[{hostname}]" if ":" in hostname else hostname
            try:
                port = parsed.port
            except ValueError:
                return _OMITTED_TEXT
            netloc = f"{host}:{port}" if port is not None else host
            value = urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
        return value
