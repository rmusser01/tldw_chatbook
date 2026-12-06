"""Pure Console draft domain controller (ADR-375 Phase 3, Task 10).

Zero Textual DOM imports: owns revision-pinned send capture
(:class:`ConsoleDraftStash`), :class:`PasteChip` staging/expansion/undo,
ADR-094 strict physical-typing Raw CLI provenance, ADR-297 fail-closed
SHA-256 prompt-improvement transactions, safe prompt-history recall, and
ghost-text prefix matching independently of widget layout.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

from ...config import (
    DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    MAX_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    MIN_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    coerce_bool_setting,
    coerce_int_setting,
)

if TYPE_CHECKING:
    from ...Chat.prompt_history import PromptHistory
    from .deck_tray import PasteChipProjection

_CollapseState = Literal["literal", "collapsed", "confirm", "expanded"]
DraftSegmentOrigin = Literal["literal", "paste", "inline_file"]
DraftSelection = tuple[int, int] | Literal["all"] | None

_VALID_COLLAPSE_STATES = frozenset({"literal", "collapsed", "confirm", "expanded"})
_VALID_DRAFT_ORIGINS = frozenset({"literal", "paste", "inline_file"})
_SNAPSHOT_FINGERPRINT_DOMAIN = b"tldw.console.composer.snapshot.v1\0"
_PROJECTION_FINGERPRINT_DOMAIN = b"tldw.console.composer.projection.v1\0"
_PLACEHOLDER_MAC_DOMAIN = b"tldw.console.composer.placeholder.v1\0"
_PLACEHOLDER_PREFIX = "[[TLDW_PROTECTED:"
_PLACEHOLDER_PATTERN = re.compile(
    r"\[\[TLDW_PROTECTED:([0-9a-f]{20}):(\d+):([0-9a-f]{24})\]\]"
)
_PLACEHOLDER_CANDIDATE_PATTERN = re.compile(r"\[\[TLDW_PROTECTED:[^\]]*\]\]")
_MULTILINE_PASTE_LINE_THRESHOLD = 6
_BANG_KEYS = frozenset({"!", "exclamation_mark"})
_SPACE_KEYS = frozenset({" ", "space"})


class ComposerTransactionValidationError(ValueError):
    """Raised when a composer improvement transaction fails closed."""


@dataclass(frozen=True)
class ComposerDraftSegmentSnapshot:
    """Deeply immutable public representation of one composer segment."""

    text: str
    origin: DraftSegmentOrigin
    collapse_state: _CollapseState
    label: str | None
    generated_boundary: bool = False
    paste_block: bool = False


@dataclass(frozen=True)
class ComposerDraftSnapshot:
    """Exact immutable composer state captured for one improvement request."""

    segments: tuple[ComposerDraftSegmentSnapshot, ...]
    cursor_index: int
    selection: DraftSelection
    edit_serial: int
    generation: int
    fingerprint: str


@dataclass(frozen=True)
class ComposerModelProjection:
    """Provider-safe text plus opaque inline-file placeholder metadata."""

    text: str
    placeholder_nonce: str
    placeholder_ids: tuple[str, ...]
    fingerprint: str


def _snapshot_fingerprint(
    *,
    segments: tuple[ComposerDraftSegmentSnapshot, ...],
    cursor_index: int,
    selection: DraftSelection,
    edit_serial: int,
    generation: int,
) -> str:
    """Return a deterministic, domain-separated digest of exact draft state."""
    payload = {
        "cursor_index": cursor_index,
        "edit_serial": edit_serial,
        "generation": generation,
        "segments": [
            {
                "collapse_state": segment.collapse_state,
                "label": segment.label,
                "origin": segment.origin,
                "generated_boundary": segment.generated_boundary,
                "paste_block": segment.paste_block,
                "text": segment.text,
            }
            for segment in segments
        ],
        "selection": list(selection) if isinstance(selection, tuple) else selection,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(_SNAPSHOT_FINGERPRINT_DOMAIN + encoded).hexdigest()


def _projection_fingerprint(
    text: str, placeholder_nonce: str, placeholder_ids: tuple[str, ...]
) -> str:
    """Return a deterministic, domain-separated digest of a model projection."""
    payload = json.dumps(
        {
            "placeholder_ids": list(placeholder_ids),
            "placeholder_nonce": placeholder_nonce,
            "text": text,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(_PROJECTION_FINGERPRINT_DOMAIN + payload).hexdigest()


@dataclass
class _DraftSegment:
    """Private composer segment with canonical payload and display state."""

    text: str
    origin: DraftSegmentOrigin = "literal"
    collapse_state: _CollapseState = "literal"
    label: str | None = None
    generated_boundary: bool = False
    paste_block: bool = False


@dataclass
class ConsoleDraftStash:
    """A revision-pinned draft captured synchronously for send admission.

    The snapshot is intentionally non-destructive.  ``edit_serial`` and
    ``generation`` identify the accepted revision while ``segments`` preserve
    paste provenance if a caller still needs the legacy restore path.
    """

    segments: list[_DraftSegment]
    text: str
    has_paste: bool
    raw_cli_prefix_typed: bool = False
    edit_serial: int = 0
    generation: int = 0
    #: The dispatched form of an escaped ``\! `` chat draft: the composer
    #: shows ``text`` behind one backslash (TASK-33620.15.2).
    escape_removed: bool = False


@dataclass(frozen=True, slots=True)
class ConsoleRawDraft:
    """Pure classification of one captured Console draft."""

    kind: Literal["chat", "escaped_chat", "raw"]
    text: str


def classify_console_raw_draft(stash: ConsoleDraftStash) -> ConsoleRawDraft:
    """Classify a captured draft without deriving trust from its text."""
    if stash.text.startswith(r"\! "):
        return ConsoleRawDraft("escaped_chat", stash.text[1:])
    if stash.raw_cli_prefix_typed and stash.text.startswith("! "):
        return ConsoleRawDraft("raw", stash.text[2:])
    return ConsoleRawDraft("chat", stash.text)


def unescape_console_raw_chat_stash(stash: ConsoleDraftStash) -> ConsoleDraftStash:
    """Remove one raw-chat escape while preserving segment provenance."""
    if not stash.text.startswith(r"\! "):
        return stash
    escaped_text = stash.text[1:]
    segments = [replace(segment) for segment in stash.segments]
    if not segments and escaped_text:
        segments = [_DraftSegment(escaped_text)]
    for index, segment in enumerate(segments):
        if segment.text:
            if segment.text.startswith("\\"):
                segments[index] = replace(segment, text=segment.text[1:])
            break
    return replace(
        stash,
        segments=segments,
        text=escaped_text,
        raw_cli_prefix_typed=False,
        escape_removed=True,
    )


@dataclass(frozen=True)
class _DraftHistorySnapshot:
    """Undo/redo entry with bounded structured state and flat compatibility."""

    text: str
    cursor_index: int
    segments: tuple[ComposerDraftSegmentSnapshot, ...] | None = field(
        default=None,
        repr=False,
    )


class _HistoryStack(list[_DraftHistorySnapshot]):
    """List-compatible exported stack carrying the current structured draft."""

    def __init__(
        self,
        entries: list[_DraftHistorySnapshot],
        *,
        current_text: str | None = None,
        current_segments: tuple[ComposerDraftSegmentSnapshot, ...] | None = None,
        current_cursor: int | None = None,
    ) -> None:
        super().__init__(entries)
        self.current_text = current_text
        self.current_segments = current_segments
        self.current_cursor = current_cursor


#: Public alias for the (undo stack, redo stack) pair `export_undo_history`
#: returns and `restore_undo_history` accepts (TASK-1281 N2) -- lets a
#: caller like `ChatScreen` type its own per-session history map without
#: reaching for the private `_DraftHistorySnapshot` name or falling back to
#: `Any`.
ConsoleComposerUndoHistory = tuple[
    list[_DraftHistorySnapshot], list[_DraftHistorySnapshot]
]


@dataclass(frozen=True)
class ComposerTransactionCheckpoint:
    """Opaque rollback state for one coordinated composer mutation."""

    draft: ComposerDraftSnapshot = field(repr=False)
    undo_stack: tuple[_DraftHistorySnapshot, ...] = field(repr=False)
    redo_stack: tuple[_DraftHistorySnapshot, ...] = field(repr=False)
    improvement_undo: ComposerDraftSnapshot | None = field(repr=False)
    coalescing_active: bool = field(repr=False)


def snapshot_segment_is_paste_block(segment: ComposerDraftSegmentSnapshot) -> bool:
    """Return whether an immutable segment owns paste-block semantics."""
    return (
        segment.origin == "paste"
        and segment.paste_block
        and segment.collapse_state in {"collapsed", "confirm", "expanded"}
    )


def snapshot_generated_boundaries_are_owned(
    segments: tuple[ComposerDraftSegmentSnapshot, ...],
) -> bool:
    """Return whether every generated newline joins two paste blocks."""
    return all(
        not segment.generated_boundary
        or (
            index > 0
            and index + 1 < len(segments)
            and snapshot_segment_is_paste_block(segments[index - 1])
            and snapshot_segment_is_paste_block(segments[index + 1])
        )
        for index, segment in enumerate(segments)
    )


def history_entry_is_valid(
    entry: object, *, structured_segment_cap: int = 512
) -> bool:
    """Validate one serialized undo/redo history snapshot defensively."""
    if (
        not isinstance(entry, _DraftHistorySnapshot)
        or type(entry.text) is not str
        or type(entry.cursor_index) is not int
        or not 0 <= entry.cursor_index <= len(entry.text)
    ):
        return False
    if entry.segments is None:
        return True
    if (
        type(entry.segments) is not tuple
        or len(entry.segments) > structured_segment_cap
        or sum(len(seg.text) for seg in entry.segments) != len(entry.text)
        or "".join(seg.text for seg in entry.segments) != entry.text
    ):
        return False
    for seg in entry.segments:
        if not isinstance(seg, ComposerDraftSegmentSnapshot):
            return False
        if (
            not seg.text
            or seg.origin not in _VALID_DRAFT_ORIGINS
            or seg.collapse_state not in _VALID_COLLAPSE_STATES
            or (seg.label is not None and not isinstance(seg.label, str))
            or type(seg.generated_boundary) is not bool
            or type(seg.paste_block) is not bool
            or (seg.paste_block and seg.origin != "paste")
        ):
            return False
        if seg.generated_boundary and (
            seg.text != "\n"
            or seg.origin != "literal"
            or seg.collapse_state != "literal"
            or seg.label is not None
            or seg.paste_block
        ):
            return False
    return snapshot_generated_boundaries_are_owned(entry.segments)


def validate_transaction_checkpoint(
    checkpoint: object,
    *,
    structured_segment_cap: int = 512,
) -> None:
    """Validate a captured rollback checkpoint before mutating draft state."""
    if not isinstance(checkpoint, ComposerTransactionCheckpoint):
        raise ComposerTransactionValidationError(
            "Composer transaction checkpoint has an unsupported shape."
        )
    validate_snapshot_shape(checkpoint.draft)
    if checkpoint.improvement_undo is not None:
        validate_snapshot_shape(checkpoint.improvement_undo)
    if (
        type(checkpoint.undo_stack) is not tuple
        or type(checkpoint.redo_stack) is not tuple
        or type(checkpoint.coalescing_active) is not bool
    ):
        raise ComposerTransactionValidationError(
            "Composer transaction checkpoint history is invalid."
        )
    if any(
        not history_entry_is_valid(
            entry, structured_segment_cap=structured_segment_cap
        )
        for entry in (*checkpoint.undo_stack, *checkpoint.redo_stack)
    ):
        raise ComposerTransactionValidationError(
            "Composer transaction checkpoint history is invalid."
        )


def validate_snapshot_shape(snapshot: ComposerDraftSnapshot) -> None:
    """Validate a public snapshot and its deterministic fingerprint."""
    if not isinstance(snapshot, ComposerDraftSnapshot):
        raise ComposerTransactionValidationError(
            "Composer snapshot has an unsupported shape."
        )
    if type(snapshot.segments) is not tuple:
        raise ComposerTransactionValidationError(
            "Composer snapshot segments must be an immutable tuple."
        )
    for segment in snapshot.segments:
        if not isinstance(segment, ComposerDraftSegmentSnapshot):
            raise ComposerTransactionValidationError(
                "Composer snapshot contains an unsupported segment."
            )
        if not isinstance(segment.text, str) or not segment.text:
            raise ComposerTransactionValidationError(
                "Composer snapshot segment text must be a non-empty string."
            )
        if (
            not isinstance(segment.origin, str)
            or segment.origin not in _VALID_DRAFT_ORIGINS
        ):
            raise ComposerTransactionValidationError(
                "Composer snapshot segment origin is invalid."
            )
        if (
            not isinstance(segment.collapse_state, str)
            or segment.collapse_state not in _VALID_COLLAPSE_STATES
        ):
            raise ComposerTransactionValidationError(
                "Composer snapshot collapse state is invalid."
            )
        if segment.label is not None and not isinstance(segment.label, str):
            raise ComposerTransactionValidationError(
                "Composer snapshot segment label is invalid."
            )
        if type(segment.generated_boundary) is not bool:
            raise ComposerTransactionValidationError(
                "Composer snapshot generated-boundary state is invalid."
            )
        if type(segment.paste_block) is not bool:
            raise ComposerTransactionValidationError(
                "Composer snapshot paste-block state is invalid."
            )
        if segment.generated_boundary and (
            segment.text != "\n"
            or segment.origin != "literal"
            or segment.collapse_state != "literal"
            or segment.label is not None
            or segment.paste_block
        ):
            raise ComposerTransactionValidationError(
                "Composer snapshot generated boundary is invalid."
            )
        if segment.paste_block and segment.origin != "paste":
            raise ComposerTransactionValidationError(
                "Composer snapshot paste-block ownership is invalid."
            )
    if not snapshot_generated_boundaries_are_owned(snapshot.segments):
        raise ComposerTransactionValidationError(
            "Composer snapshot generated boundary is orphaned."
        )

    draft_length = sum(len(segment.text) for segment in snapshot.segments)
    if (
        type(snapshot.cursor_index) is not int
        or snapshot.cursor_index < 0
        or snapshot.cursor_index > draft_length
    ):
        raise ComposerTransactionValidationError(
            "Composer snapshot cursor is outside the draft."
        )
    selection = snapshot.selection
    if selection == "all":
        if draft_length == 0:
            raise ComposerTransactionValidationError(
                "An empty composer snapshot cannot have a full selection."
            )
    elif selection is not None:
        if type(selection) is not tuple or len(selection) != 2:
            raise ComposerTransactionValidationError(
                "Composer snapshot selection is invalid."
            )
        start, end = selection
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or start > end
            or end > draft_length
        ):
            raise ComposerTransactionValidationError(
                "Composer snapshot selection is outside the draft."
            )
    if type(snapshot.edit_serial) is not int or snapshot.edit_serial < 0:
        raise ComposerTransactionValidationError(
            "Composer snapshot edit serial is invalid."
        )
    if type(snapshot.generation) is not int or snapshot.generation < 0:
        raise ComposerTransactionValidationError(
            "Composer snapshot generation is invalid."
        )
    if not isinstance(snapshot.fingerprint, str):
        raise ComposerTransactionValidationError(
            "Composer snapshot fingerprint is invalid."
        )
    expected = _snapshot_fingerprint(
        segments=snapshot.segments,
        cursor_index=snapshot.cursor_index,
        selection=snapshot.selection,
        edit_serial=snapshot.edit_serial,
        generation=snapshot.generation,
    )
    if not hmac.compare_digest(snapshot.fingerprint, expected):
        raise ComposerTransactionValidationError(
            "Composer snapshot fingerprint does not match its state."
        )


def validate_request_nonce(request_nonce: str) -> None:
    """Reject empty, control-bearing, whitespace, or oversized nonces."""
    if (
        not isinstance(request_nonce, str)
        or not request_nonce
        or len(request_nonce) > 128
        or not request_nonce.isprintable()
        or any(character.isspace() for character in request_nonce)
    ):
        raise ComposerTransactionValidationError(
            "Projection request nonce is invalid."
        )


def placeholder_nonce_id(request_nonce: str) -> str:
    """Return an opaque request identifier without exposing the raw nonce."""
    return hashlib.sha256(request_nonce.encode("utf-8")).hexdigest()[:20]


def build_placeholder_token(
    placeholder_secret: bytes,
    snapshot: ComposerDraftSnapshot,
    *,
    nonce_id: str,
    ordinal: int,
) -> str:
    """Build an authenticated opaque placeholder for one protected segment."""
    message = (
        _PLACEHOLDER_MAC_DOMAIN
        + snapshot.fingerprint.encode("ascii")
        + b"\0"
        + nonce_id.encode("ascii")
        + b"\0"
        + str(ordinal).encode("ascii")
    )
    mac = hmac.new(placeholder_secret, message, hashlib.sha256).hexdigest()[:24]
    return f"{_PLACEHOLDER_PREFIX}{nonce_id}:{ordinal}:{mac}]]"


def validate_projection_shape(projection: ComposerModelProjection) -> None:
    """Validate a public model projection and its deterministic fingerprint."""
    if not isinstance(projection, ComposerModelProjection):
        raise ComposerTransactionValidationError(
            "Composer model projection has an unsupported shape."
        )
    if not isinstance(projection.text, str):
        raise ComposerTransactionValidationError(
            "Composer model projection text must be a string."
        )
    validate_request_nonce(projection.placeholder_nonce)
    if type(projection.placeholder_ids) is not tuple or any(
        not isinstance(token, str) for token in projection.placeholder_ids
    ):
        raise ComposerTransactionValidationError(
            "Composer model projection placeholder IDs must be a tuple of strings."
        )
    if not isinstance(projection.fingerprint, str):
        raise ComposerTransactionValidationError(
            "Composer model projection fingerprint is invalid."
        )
    expected = _projection_fingerprint(
        projection.text,
        projection.placeholder_nonce,
        projection.placeholder_ids,
    )
    if not hmac.compare_digest(projection.fingerprint, expected):
        raise ComposerTransactionValidationError(
            "Composer model projection fingerprint does not match its state."
        )


def project_snapshot_with_secret(
    placeholder_secret: bytes,
    snapshot: ComposerDraftSnapshot,
    *,
    request_nonce: str,
) -> ComposerModelProjection:
    """Project improvable text while replacing inline files with opaque tokens."""
    validate_snapshot_shape(snapshot)
    validate_request_nonce(request_nonce)
    improvable_text = "".join(
        segment.text
        for segment in snapshot.segments
        if segment.origin != "inline_file"
    )
    if _PLACEHOLDER_PREFIX in improvable_text:
        raise ComposerTransactionValidationError(
            "Improvable composer text contains reserved placeholder syntax."
        )
    if request_nonce in improvable_text:
        raise ComposerTransactionValidationError(
            "Projection request nonce collision with user-authored text."
        )

    nonce_id = placeholder_nonce_id(request_nonce)
    placeholder_ids: list[str] = []
    projected_parts: list[str] = []
    protected_ordinal = 0
    for segment in snapshot.segments:
        if segment.origin != "inline_file":
            projected_parts.append(segment.text)
            continue
        token = build_placeholder_token(
            placeholder_secret,
            snapshot,
            nonce_id=nonce_id,
            ordinal=protected_ordinal,
        )
        protected_ordinal += 1
        if token in improvable_text:
            raise ComposerTransactionValidationError(
                "Protected placeholder collides with user-authored text."
            )
        placeholder_ids.append(token)
        projected_parts.append(token)

    text = "".join(projected_parts)
    ids = tuple(placeholder_ids)
    return ComposerModelProjection(
        text=text,
        placeholder_nonce=request_nonce,
        placeholder_ids=ids,
        fingerprint=_projection_fingerprint(text, request_nonce, ids),
    )


def validate_apply_parts(
    placeholder_secret: bytes,
    snapshot: ComposerDraftSnapshot,
    rewritten_model_text: str,
) -> tuple[list[_DraftSegment], str]:
    """Validate protected tokens and construct the detached apply result."""
    if not isinstance(rewritten_model_text, str):
        raise ComposerTransactionValidationError(
            "Improved composer text must be a string."
        )
    protected = [
        segment for segment in snapshot.segments if segment.origin == "inline_file"
    ]
    candidates = _PLACEHOLDER_CANDIDATE_PATTERN.findall(rewritten_model_text)
    prefix_count = rewritten_model_text.count(_PLACEHOLDER_PREFIX)
    if not protected:
        if prefix_count or candidates:
            raise ComposerTransactionValidationError(
                "Improved text contains an unexpected protected placeholder."
            )
        return (
            [
                _DraftSegment(
                    rewritten_model_text,
                    origin="literal",
                    collapse_state="literal",
                )
            ]
            if rewritten_model_text
            else [],
            "".join(segment.text for segment in snapshot.segments),
        )

    if prefix_count != len(protected) or len(candidates) != len(protected):
        raise ComposerTransactionValidationError(
            "Every protected placeholder must appear exactly once."
        )
    parsed = [_PLACEHOLDER_PATTERN.fullmatch(candidate) for candidate in candidates]
    if any(match is None for match in parsed):
        raise ComposerTransactionValidationError(
            "A protected placeholder was edited or malformed."
        )
    matches = [match for match in parsed if match is not None]
    nonce_ids = {match.group(1) for match in matches}
    if len(nonce_ids) != 1:
        raise ComposerTransactionValidationError(
            "Protected placeholders do not share one request identity."
        )
    nonce_id = next(iter(nonce_ids))
    expected = tuple(
        build_placeholder_token(
            placeholder_secret,
            snapshot,
            nonce_id=nonce_id,
            ordinal=index,
        )
        for index in range(len(protected))
    )
    if tuple(candidates) != expected:
        raise ComposerTransactionValidationError(
            "Protected placeholders were edited, duplicated, or reordered."
        )

    remaining = rewritten_model_text
    rebuilt: list[_DraftSegment] = []
    for token, protected_segment in zip(expected, protected, strict=True):
        leading, separator, remaining = remaining.partition(token)
        if not separator:
            raise ComposerTransactionValidationError(
                "A protected placeholder is missing from improved text."
            )
        if leading:
            rebuilt.append(
                _DraftSegment(
                    leading,
                    origin="literal",
                    collapse_state="literal",
                )
            )
        rebuilt.append(
            _DraftSegment(
                protected_segment.text,
                origin=protected_segment.origin,
                collapse_state=protected_segment.collapse_state,
                label=protected_segment.label,
            )
        )
    if remaining:
        rebuilt.append(
            _DraftSegment(
                remaining,
                origin="literal",
                collapse_state="literal",
            )
        )
    source_parts: list[str] = []
    protected_index = 0
    for segment in snapshot.segments:
        if segment.origin == "inline_file":
            source_parts.append(expected[protected_index])
            protected_index += 1
        else:
            source_parts.append(segment.text)
    return rebuilt, "".join(source_parts)


@dataclass(frozen=True, slots=True)
class PasteChip:
    """Atomic collapsed large paste or inline file staged alongside TextArea text."""

    chip_id: str
    label: str
    payload: str
    char_count: int
    line_count: int
    origin: Literal["paste", "file"] = "paste"
    insert_anchor: int | None = None
    expanded: bool = False

    def to_deck_tray_projection(self) -> PasteChipProjection:
        """Project this chip into the immutable Deck Tray view model."""
        from .deck_tray import PasteChipProjection

        return PasteChipProjection(
            chip_id=self.chip_id,
            label=self.label,
            char_count=self.char_count,
            line_count=self.line_count,
            origin=self.origin,
        )


@dataclass(frozen=True, slots=True)
class HistoryRecallResult:
    """Outcome of stepping backward/forward in prompt history."""

    text: str
    cursor_loc: tuple[int, int]
    paste_chips: tuple[PasteChip, ...]
    history_index: int
    restored_live_draft: bool = False


@dataclass(frozen=True, slots=True)
class _ImprovementUndoState:
    """Full pre-improvement controller state held for one-shot Undo."""

    snapshot: ComposerDraftSnapshot
    text: str
    cursor_loc: tuple[int, int]
    paste_chips: tuple[PasteChip, ...]
    has_literal_paste: bool = False
    literal_segment_spans: tuple[
        tuple[int, int, DraftSegmentOrigin, str | None], ...
    ] = ()


def _clean_chip_label(
    label: str | None,
    *,
    origin: Literal["paste", "file"],
) -> str:
    """Return a clean single-line chip label without leading line breaks."""
    fallback = "Inline file" if origin == "file" else "Pasted text"
    if label is None:
        return fallback
    cleaned = re.sub(r"[\r\n]+", " ", label.lstrip("\r\n")).strip()
    return cleaned or fallback


def _offset_to_cursor_loc(text: str, offset: int) -> tuple[int, int]:
    """Convert a flat character offset into ``(row, col)`` in ``text``."""
    clamped = max(0, min(offset, len(text)))
    prefix = text[:clamped]
    row = prefix.count("\n")
    last_nl = prefix.rfind("\n")
    col = clamped if last_nl == -1 else clamped - last_nl - 1
    return (row, col)


def _clamp_cursor_loc(text: str, cursor_loc: tuple[int, int]) -> tuple[int, int]:
    """Clamp ``(row, col)`` to valid line/column bounds of ``text``."""
    lines = text.split("\n")
    row = max(0, min(int(cursor_loc[0]), len(lines) - 1))
    col = max(0, min(int(cursor_loc[1]), len(lines[row])))
    return (row, col)


def _cursor_loc_to_offset(text: str, cursor_loc: tuple[int, int]) -> int:
    """Convert ``(row, col)`` into a clamped flat character offset in ``text``."""
    lines = text.split("\n")
    row = max(0, min(int(cursor_loc[0]), len(lines) - 1))
    col = max(0, min(int(cursor_loc[1]), len(lines[row])))
    return sum(len(lines[idx]) + 1 for idx in range(row)) + col


def _diff_span(prev_text: str, new_text: str) -> tuple[int, int, int]:
    """Return ``(prefix_len, old_end, new_end)`` between two strings."""
    limit = min(len(prev_text), len(new_text))
    prefix_len = 0
    while prefix_len < limit and prev_text[prefix_len] == new_text[prefix_len]:
        prefix_len += 1
    suffix_len = 0
    prev_rem = len(prev_text) - prefix_len
    new_rem = len(new_text) - prefix_len
    suffix_limit = min(prev_rem, new_rem)
    while (
        suffix_len < suffix_limit
        and prev_text[len(prev_text) - 1 - suffix_len]
        == new_text[len(new_text) - 1 - suffix_len]
    ):
        suffix_len += 1
    return prefix_len, len(prev_text) - suffix_len, len(new_text) - suffix_len


class ConsoleDraftController:
    """Pure stateful domain controller for the Console hybrid draft editor."""

    def __init__(
        self,
        *,
        history: PromptHistory | Sequence[str] | None = None,
        collapse_large_pastes: bool = True,
        paste_collapse_threshold: int = DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
    ) -> None:
        """Initialize a fresh draft controller with isolated generation state."""
        self.collapse_large_pastes = coerce_bool_setting(collapse_large_pastes, True)
        self.paste_collapse_threshold = coerce_int_setting(
            paste_collapse_threshold,
            DEFAULT_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
            minimum=MIN_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
            maximum=MAX_CONSOLE_PASTE_COLLAPSE_THRESHOLD,
        )
        self._text: str = ""
        self._cursor_loc: tuple[int, int] = (0, 0)
        self._paste_chips: list[PasteChip] = []
        self._removed_chip_undo: tuple[int, PasteChip] | None = None
        self._has_literal_paste: bool = False
        self._literal_segment_spans: list[
            tuple[int, int, DraftSegmentOrigin, str | None]
        ] = []
        self._chip_seq: int = 0
        self._edit_serial: int = 0
        self._generation: int = secrets.randbits(63)
        self._spent_generations: deque[int] = deque(maxlen=16)
        self._placeholder_secret: bytes = secrets.token_bytes(32)
        self._improvement_undo: _ImprovementUndoState | None = None
        self._raw_cli_prefix_stage_one: bool = False
        self._raw_cli_prefix_typed: bool = False
        self._history: PromptHistory | Sequence[str] | None = history
        self._history_index: int = 0
        self._stashed_live_draft: (
            tuple[str, tuple[int, int], tuple[PasteChip, ...], bool] | None
        ) = None
        self._pending_cursor_canon: int | None = None
        self._pending_after_edit_canon: int | None = None

    @property
    def text(self) -> str:
        """Editable plain-text buffer (excludes unexpanded PasteChips)."""
        return self._text

    @property
    def cursor_loc(self) -> tuple[int, int]:
        """Current ``(row, col)`` caret location inside :attr:`text`."""
        return self._cursor_loc

    @property
    def paste_chips(self) -> tuple[PasteChip, ...]:
        """Ordered tuple of currently staged paste and inline-file chips."""
        return tuple(self._paste_chips)

    @property
    def edit_serial(self) -> int:
        """Monotonic counter bumped on draft or chip mutations."""
        return self._edit_serial

    @property
    def generation(self) -> int:
        """Monotonic per-controller scope generation counter."""
        return self._generation

    @staticmethod
    def _resolved_chip_anchor(chip: PasteChip, text_len: int) -> int:
        if chip.insert_anchor is None:
            return text_len
        return max(0, min(chip.insert_anchor, text_len))

    @classmethod
    def _has_pre_prefix_chip(
        cls, chips: Sequence[PasteChip], text: str
    ) -> bool:
        """Return whether any non-empty chip resolves before offset 2 of ``text``."""
        text_len = len(text)
        return any(
            bool(chip.payload) and cls._resolved_chip_anchor(chip, text_len) < 2
            for chip in chips
        )

    def _has_nonempty_chips(self) -> bool:
        return any(bool(chip.payload) for chip in self._paste_chips)

    @property
    def raw_cli_prefix_typed(self) -> bool:
        """Whether ``! `` was physically typed at ``(0, 0..1)`` and remains intact."""
        return bool(
            self._raw_cli_prefix_typed
            and self._text.startswith("! ")
            and not self._has_pre_prefix_chip(self._paste_chips, self._text)
        )

    @property
    def improvement_undo_available(self) -> bool:
        """Whether one exact pre-improvement undo state is held."""
        return self._improvement_undo is not None

    @property
    def history_index(self) -> int:
        """Current prompt-history index (``0`` = live draft, negatives = older)."""
        return self._history_index

    def _next_chip_id(self) -> str:
        self._chip_seq += 1
        return f"chip-{self._chip_seq}"

    def set_prompt_history(
        self, history: PromptHistory | Sequence[str] | None
    ) -> None:
        """Inject or swap the prompt-history source and reset navigation."""
        self._history = history
        self._history_index = 0
        self._stashed_live_draft = None

    def clear_raw_cli_stage_one(self) -> None:
        """Cancel any partial ``!`` stage-one prefix (e.g. on blur or cursor move)."""
        self._raw_cli_prefix_stage_one = False

    def invalidate_improvement_undo(self) -> None:
        """Expire the one-shot improvement undo state."""
        self._improvement_undo = None

    def spend_captured_draft(self, stash: ConsoleDraftStash | None) -> None:
        """Record that a send consumed ``stash``'s generation."""
        if stash is not None:
            self._spent_generations.append(stash.generation)

    def captured_draft_spent(self, stash: ConsoleDraftStash | None) -> bool:
        """Return whether ``stash``'s generation has already been spent."""
        return stash is not None and stash.generation in self._spent_generations

    def load_text(
        self,
        text: str,
        *,
        cursor_loc: tuple[int, int] | None = None,
        paste_chips: Sequence[PasteChip] = (),
        raw_cli_prefix_typed: bool = False,
        clear_improvement_undo: bool = True,
        preserve_edit_serial: bool = False,
    ) -> None:
        """Programmatically replace draft text and optional staged chips."""
        self._raw_cli_prefix_stage_one = False
        self._text = text
        if cursor_loc is None:
            self._cursor_loc = _offset_to_cursor_loc(text, len(text))
        else:
            self._cursor_loc = _clamp_cursor_loc(text, cursor_loc)
        normalized_chips: list[PasteChip] = []
        for chip in paste_chips:
            if chip.insert_anchor is not None:
                clamped_anchor = max(0, min(chip.insert_anchor, len(text)))
                if clamped_anchor != chip.insert_anchor:
                    chip = replace(chip, insert_anchor=clamped_anchor)
            normalized_chips.append(chip)
        self._paste_chips = normalized_chips
        self._raw_cli_prefix_typed = bool(
            raw_cli_prefix_typed
            and text.startswith("! ")
            and not self._has_pre_prefix_chip(normalized_chips, text)
        )
        self._removed_chip_undo = None
        self._has_literal_paste = False
        self._literal_segment_spans = []
        if clear_improvement_undo:
            self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        self._pending_after_edit_canon = None
        if not preserve_edit_serial:
            self._edit_serial += 1
        self._generation += 1

    def _adjust_anchors_for_text_edit(
        self,
        prev_text: str,
        new_text: str,
        *,
        cursor_canon: int | None = None,
    ) -> None:
        """Keep anchored PasteChips aligned across edits to ``self._text``."""
        if prev_text == new_text or not self._paste_chips:
            return
        edit_start, old_end, new_end = _diff_span(prev_text, new_text)
        delta = new_end - old_end
        spans_by_id = (
            {
                chip.chip_id: (canon_start, canon_end)
                for canon_start, canon_end, chip in self.chip_canonical_spans()
            }
            if cursor_canon is not None
            else {}
        )
        updated: list[PasteChip] = []
        for chip in self._paste_chips:
            if chip.insert_anchor is None:
                if (
                    delta > 0
                    and old_end == edit_start == len(prev_text)
                    and cursor_canon is not None
                    and chip.chip_id in spans_by_id
                    and cursor_canon > spans_by_id[chip.chip_id][0]
                ):
                    updated.append(replace(chip, insert_anchor=edit_start))
                else:
                    updated.append(chip)
                continue
            anchor = chip.insert_anchor
            if anchor < edit_start:
                new_anchor = anchor
            elif anchor == edit_start:
                if (
                    delta > 0
                    and old_end == edit_start
                    and cursor_canon is not None
                    and chip.chip_id in spans_by_id
                    and cursor_canon <= spans_by_id[chip.chip_id][0]
                ):
                    new_anchor = anchor + delta
                else:
                    new_anchor = anchor
            elif anchor >= old_end:
                new_anchor = anchor + delta
            else:
                new_anchor = edit_start
            new_anchor = max(0, min(new_anchor, len(new_text)))
            updated.append(
                replace(chip, insert_anchor=new_anchor)
                if new_anchor != anchor
                else chip
            )
        self._paste_chips = updated

    def _adjust_literal_spans_for_edit(
        self,
        edit_start: int,
        old_end: int,
        new_end: int,
    ) -> None:
        """Shift or split inline literal-paste spans across a buffer edit."""
        if not self._literal_segment_spans:
            return
        delta = new_end - old_end
        updated: list[tuple[int, int, DraftSegmentOrigin, str | None]] = []
        for span_start, span_end, origin, label in self._literal_segment_spans:
            if span_end <= edit_start:
                updated.append((span_start, span_end, origin, label))
            elif span_start >= old_end:
                updated.append(
                    (span_start + delta, span_end + delta, origin, label)
                )
            else:
                if span_start < edit_start:
                    updated.append((span_start, edit_start, origin, label))
                if span_end > old_end:
                    updated.append(
                        (old_end + delta, span_end + delta, origin, label)
                    )
        self._literal_segment_spans = updated

    def _record_literal_span(
        self,
        start: int,
        end: int,
        origin: DraftSegmentOrigin,
        label: str | None = None,
    ) -> None:
        """Record a non-overlapping inline literal-paste/file span."""
        if end <= start or origin == "literal":
            return
        self._literal_segment_spans.append((start, end, origin, label))
        self._literal_segment_spans.sort(key=lambda item: (item[0], item[1]))

    @staticmethod
    def _edit_preserves_raw_prefix(
        *,
        prev_text: str,
        new_text: str,
        new_cursor_offset: int,
        from_paste: bool,
        replaces_selection: bool,
    ) -> bool:
        """Return whether an edit from an already-armed draft leaves ``! `` untouched."""
        if replaces_selection or not new_text.startswith("! "):
            return False
        if new_text == prev_text:
            return True
        if len(new_text) > len(prev_text):
            added = len(new_text) - len(prev_text)
            ins_start = new_cursor_offset - added
            return (
                new_cursor_offset >= 2
                and ins_start >= 2
                and new_text[:ins_start] + new_text[new_cursor_offset:] == prev_text
            )
        if not from_paste and len(new_text) < len(prev_text):
            deleted_len = len(prev_text) - len(new_text)
            return (
                new_cursor_offset >= 2
                and prev_text[:new_cursor_offset]
                + prev_text[new_cursor_offset + deleted_len :]
                == new_text
            )
        return False

    def apply_text_edit(
        self,
        new_text: str,
        cursor_loc: tuple[int, int],
        *,
        typed_key: str | None = None,
        from_paste: bool = False,
        replaces_selection: bool = False,
    ) -> None:
        """Apply an interactive buffer edit and enforce ADR-094 provenance."""
        prev_text = self._text
        prev_cursor_offset = _cursor_loc_to_offset(prev_text, self._cursor_loc)
        prev_stage_one = self._raw_cli_prefix_stage_one
        prev_has_nonempty_chips = self._has_nonempty_chips()
        prev_typed = (
            self._raw_cli_prefix_typed
            and prev_text.startswith("! ")
            and not self._has_pre_prefix_chip(self._paste_chips, prev_text)
        )

        clamped_cursor = _clamp_cursor_loc(new_text, cursor_loc)
        new_cursor_offset = _cursor_loc_to_offset(new_text, clamped_cursor)
        pending_canon = self._pending_cursor_canon
        self._pending_cursor_canon = None
        pre_canon_starts = (
            {chip.chip_id: start for start, _end, chip in self.chip_canonical_spans()}
            if (pending_canon is not None and self._paste_chips)
            else None
        )

        self._adjust_anchors_for_text_edit(
            prev_text,
            new_text,
            cursor_canon=pending_canon,
        )
        if prev_text != new_text:
            edit_start, old_end, new_end = _diff_span(prev_text, new_text)
            self._adjust_literal_spans_for_edit(edit_start, old_end, new_end)
            if from_paste and new_end > edit_start:
                self._record_literal_span(edit_start, new_end, "paste", None)
        self._text = new_text
        self._cursor_loc = clamped_cursor
        if pre_canon_starts is not None and pending_canon is not None and self._paste_chips:
            new_len = len(new_text)
            shift = sum(
                len(chip.payload)
                for chip in self._paste_chips
                if (
                    (anchor := self._resolved_chip_anchor(chip, new_len)) < new_cursor_offset
                    or (
                        anchor == new_cursor_offset
                        and pre_canon_starts.get(chip.chip_id, pending_canon + 1)
                        < pending_canon
                    )
                )
            )
            self._pending_after_edit_canon = new_cursor_offset + shift
        else:
            self._pending_after_edit_canon = None
        self._removed_chip_undo = None
        self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        if self._literal_segment_spans:
            self._has_literal_paste = True
        elif from_paste and new_text != prev_text:
            self._has_literal_paste = True
        self._edit_serial += 1
        self._generation += 1

        # ADR-094 provenance transitions:
        # Stage 1 arms only on physical "!" typed into an empty draft without staged chips.
        if (
            not from_paste
            and not replaces_selection
            and not prev_has_nonempty_chips
            and prev_text == ""
            and prev_cursor_offset == 0
            and new_text == "!"
            and clamped_cursor == (0, 1)
            and typed_key in _BANG_KEYS
        ):
            self._raw_cli_prefix_stage_one = True
            self._raw_cli_prefix_typed = False
            return

        # Stage 2 arms only on physical " " immediately after stage 1 at (0, 1) -> (0, 2).
        if (
            prev_stage_one
            and not from_paste
            and not replaces_selection
            and not self._has_nonempty_chips()
            and prev_text == "!"
            and prev_cursor_offset == 1
            and new_text == "! "
            and clamped_cursor == (0, 2)
            and typed_key in _SPACE_KEYS
        ):
            self._raw_cli_prefix_stage_one = False
            self._raw_cli_prefix_typed = True
            return

        self._raw_cli_prefix_stage_one = False
        if (
            prev_typed
            and not self._has_pre_prefix_chip(self._paste_chips, new_text)
            and self._edit_preserves_raw_prefix(
                prev_text=prev_text,
                new_text=new_text,
                new_cursor_offset=new_cursor_offset,
                from_paste=from_paste,
                replaces_selection=replaces_selection,
            )
        ):
            self._raw_cli_prefix_typed = True
        else:
            self._raw_cli_prefix_typed = False

    def should_collapse_paste(self, payload: str) -> bool:
        """Return whether ``payload`` exceeds the single-line or multiline threshold."""
        if not self.collapse_large_pastes:
            return False
        return (
            len(payload) > self.paste_collapse_threshold
            or payload.count("\n") >= _MULTILINE_PASTE_LINE_THRESHOLD
        )

    def stage_paste_or_file(
        self,
        payload: str,
        *,
        origin: Literal["paste", "file"] = "paste",
        label: str | None = None,
        insert_anchor: int | None = None,
        insert_before_chip_id: str | None = None,
    ) -> PasteChip:
        """Stage a collapsed large paste or inline-file chip without touching raw trust."""
        self._raw_cli_prefix_stage_one = False
        clamped_anchor = (
            None
            if insert_anchor is None
            else max(0, min(int(insert_anchor), len(self._text)))
        )
        chip = PasteChip(
            chip_id=self._next_chip_id(),
            label=_clean_chip_label(label, origin=origin),
            payload=payload,
            char_count=len(payload),
            line_count=payload.count("\n") + 1,
            origin=origin,
            insert_anchor=clamped_anchor,
            expanded=False,
        )
        insert_idx = (
            next(
                (
                    idx
                    for idx, existing in enumerate(self._paste_chips)
                    if existing.chip_id == insert_before_chip_id
                ),
                None,
            )
            if insert_before_chip_id is not None
            else None
        )
        if insert_idx is not None:
            self._paste_chips.insert(insert_idx, chip)
        else:
            self._paste_chips.append(chip)
        self._removed_chip_undo = None
        self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        resolved_anchor = self._resolved_chip_anchor(chip, len(self._text))
        if (
            resolved_anchor < 2
            or not self._text.startswith("! ")
            or not self._raw_cli_prefix_typed
            or self._has_pre_prefix_chip(self._paste_chips, self._text)
        ):
            self._raw_cli_prefix_typed = False
        self._edit_serial += 1
        self._generation += 1
        return chip

    def stage_paste_at_canonical(
        self,
        payload: str,
        *,
        origin: Literal["paste", "file"] = "paste",
        label: str | None = None,
        insert_anchor: int,
        insert_canon: int,
    ) -> int:
        """Stage a chip ordered by ``insert_canon`` at ``insert_anchor`` and return next cursor."""
        before_chip_id = next(
            (
                existing.chip_id
                for start, _end, existing in self.chip_canonical_spans()
                if self._resolved_chip_anchor(existing, len(self._text)) == insert_anchor
                and start >= insert_canon
            ),
            None,
        )
        self.stage_paste_or_file(
            payload,
            origin=origin,
            label=label,
            insert_anchor=insert_anchor,
            insert_before_chip_id=before_chip_id,
        )
        return insert_canon + len(payload)

    def expand_paste_chip(
        self, chip_id: str | None = None
    ) -> tuple[str, PasteChip] | None:
        """Expand the targeted (or latest) PasteChip into ``self.text``."""
        self._raw_cli_prefix_stage_one = False
        if not self._paste_chips:
            return None
        if chip_id is None:
            target_idx = len(self._paste_chips) - 1
        else:
            target_idx = next(
                (
                    idx
                    for idx, chip in enumerate(self._paste_chips)
                    if chip.chip_id == chip_id
                ),
                -1,
            )
            if target_idx < 0:
                return None

        chip = self._paste_chips.pop(target_idx)
        insert_pos = (
            len(self._text)
            if chip.insert_anchor is None
            else max(0, min(chip.insert_anchor, len(self._text)))
        )
        delta = len(chip.payload)
        new_text = self._text[:insert_pos] + chip.payload + self._text[insert_pos:]

        updated_chips: list[PasteChip] = []
        for idx, remaining in enumerate(self._paste_chips):
            if remaining.insert_anchor is None:
                updated_chips.append(remaining)
                continue
            anchor = remaining.insert_anchor
            if anchor > insert_pos or (anchor == insert_pos and idx >= target_idx):
                updated_chips.append(
                    replace(remaining, insert_anchor=anchor + delta)
                )
            else:
                updated_chips.append(remaining)
        self._paste_chips = updated_chips
        self._adjust_literal_spans_for_edit(insert_pos, insert_pos, insert_pos + delta)
        if chip.origin == "paste":
            self._record_literal_span(insert_pos, insert_pos + delta, "paste", None)
        self._text = new_text
        self._cursor_loc = _offset_to_cursor_loc(new_text, insert_pos + delta)
        self._removed_chip_undo = None
        self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        if chip.origin == "paste":
            self._has_literal_paste = True
        if not (
            self._raw_cli_prefix_typed
            and insert_pos >= 2
            and new_text.startswith("! ")
            and not self._has_pre_prefix_chip(self._paste_chips, new_text)
        ):
            self._raw_cli_prefix_typed = False
        self._edit_serial += 1
        self._generation += 1
        return (self._text, chip)

    def remove_paste_chip(self, chip_id: str) -> PasteChip | None:
        """Remove a staged PasteChip and remember it in a 1-slot undo buffer."""
        self._raw_cli_prefix_stage_one = False
        target_idx = next(
            (
                idx
                for idx, chip in enumerate(self._paste_chips)
                if chip.chip_id == chip_id
            ),
            -1,
        )
        if target_idx < 0:
            return None
        chip = self._paste_chips.pop(target_idx)
        self._removed_chip_undo = (target_idx, chip)
        self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        if not self.raw_cli_prefix_typed:
            self._raw_cli_prefix_typed = False
        self._edit_serial += 1
        self._generation += 1
        return chip

    def restore_removed_paste_chip(self) -> PasteChip | None:
        """Restore the most recently removed PasteChip at its prior index."""
        self._raw_cli_prefix_stage_one = False
        if self._removed_chip_undo is None:
            return None
        idx, chip = self._removed_chip_undo
        self._removed_chip_undo = None
        if chip.insert_anchor is not None:
            clamped = max(0, min(chip.insert_anchor, len(self._text)))
            if clamped != chip.insert_anchor:
                chip = replace(chip, insert_anchor=clamped)
        insert_idx = max(0, min(idx, len(self._paste_chips)))
        self._paste_chips.insert(insert_idx, chip)
        self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        resolved_anchor = self._resolved_chip_anchor(chip, len(self._text))
        if resolved_anchor < 2 or not self.raw_cli_prefix_typed:
            self._raw_cli_prefix_typed = False
        self._edit_serial += 1
        self._generation += 1
        return chip

    def _ordered_chips(self) -> list[tuple[int, PasteChip]]:
        """Return ``(anchor_offset_in_text, chip)`` pairs in canonical assembly order."""
        text_len = len(self._text)
        indexed: list[tuple[int, int, PasteChip]] = []
        for idx, chip in enumerate(self._paste_chips):
            anchor = (
                text_len
                if chip.insert_anchor is None
                else max(0, min(chip.insert_anchor, text_len))
            )
            indexed.append((anchor, idx, chip))
        indexed.sort(key=lambda item: (item[0], item[1]))
        return [(anchor, chip) for anchor, _, chip in indexed]

    def chip_canonical_spans(self) -> list[tuple[int, int, PasteChip]]:
        """Return ``(canon_start, canon_end, chip)`` tuples in canonical text order."""
        spans: list[tuple[int, int, PasteChip]] = []
        pos = 0
        buf_cursor = 0
        for anchor, chip in self._ordered_chips():
            if anchor > buf_cursor:
                pos += anchor - buf_cursor
                buf_cursor = anchor
            end = pos + len(chip.payload)
            spans.append((pos, end, chip))
            pos = end
        return spans

    def build_stash_from_segments(
        self,
        segments: Sequence[_DraftSegment | ComposerDraftSegmentSnapshot],
        *,
        raw_cli_prefix_typed: bool = False,
    ) -> ConsoleDraftStash:
        """Build a ``ConsoleDraftStash`` from literal segments or snapshot segments."""
        draft_segments = [
            replace(seg)
            if isinstance(seg, _DraftSegment)
            else _DraftSegment(
                text=seg.text,
                origin=seg.origin,
                collapse_state=seg.collapse_state,
                label=seg.label,
                generated_boundary=seg.generated_boundary,
                paste_block=seg.paste_block,
            )
            for seg in segments
        ]
        text = "".join(seg.text for seg in draft_segments)
        return ConsoleDraftStash(
            segments=draft_segments,
            text=text,
            has_paste=any(seg.origin != "literal" for seg in draft_segments),
            raw_cli_prefix_typed=raw_cli_prefix_typed,
            edit_serial=self._edit_serial,
            generation=self._generation,
        )

    def _emit_literal_slice(
        self,
        segments: list[_DraftSegment],
        slice_start: int,
        slice_end: int,
    ) -> None:
        """Append literal or inline-paste sub-segments covering ``[slice_start, slice_end)``."""
        if slice_end <= slice_start:
            return
        if not self._literal_segment_spans:
            segments.append(_DraftSegment(self._text[slice_start:slice_end]))
            return
        pos = slice_start
        for span_start, span_end, origin, label in self._literal_segment_spans:
            if span_end <= pos:
                continue
            if span_start >= slice_end:
                break
            if span_start > pos:
                segments.append(_DraftSegment(self._text[pos:span_start]))
            seg_start = max(pos, span_start)
            seg_end = min(span_end, slice_end)
            segments.append(
                _DraftSegment(
                    self._text[seg_start:seg_end],
                    origin=origin,
                    collapse_state="literal",
                    label=label,
                    paste_block=(origin == "paste"),
                )
            )
            pos = seg_end
            if pos >= slice_end:
                break
        if pos < slice_end:
            segments.append(_DraftSegment(self._text[pos:slice_end]))

    def _assemble_segments(self) -> list[_DraftSegment]:
        """Assemble non-empty canonical segments from ``_text`` and ``_paste_chips``."""
        segments: list[_DraftSegment] = []
        cursor = 0
        for anchor, chip in self._ordered_chips():
            if anchor > cursor:
                self._emit_literal_slice(segments, cursor, anchor)
                cursor = anchor
            if chip.payload:
                seg_origin: DraftSegmentOrigin = (
                    "inline_file" if chip.origin == "file" else "paste"
                )
                collapse_state: _CollapseState = (
                    "literal" if chip.expanded else "collapsed"
                )
                segments.append(
                    _DraftSegment(
                        chip.payload,
                        origin=seg_origin,
                        collapse_state=collapse_state,
                        label=chip.label,
                        paste_block=(seg_origin == "paste"),
                    )
                )
        if cursor < len(self._text):
            self._emit_literal_slice(segments, cursor, len(self._text))
        return segments

    def canonical_text(self) -> str:
        """Assemble the exact full text payload from buffer text and staged chips."""
        return "".join(segment.text for segment in self._assemble_segments())

    def capture_stash(self) -> ConsoleDraftStash:
        """Capture an immutable revision-pinned stash for send admission."""
        self._raw_cli_prefix_stage_one = False
        segments = self._assemble_segments()
        text = "".join(segment.text for segment in segments)
        raw_trusted = bool(
            self._raw_cli_prefix_typed
            and self._text.startswith("! ")
            and not self._has_pre_prefix_chip(self._paste_chips, self._text)
        )
        if not text or not raw_trusted:
            self._raw_cli_prefix_typed = False
            raw_trusted = False
        return ConsoleDraftStash(
            segments=[replace(segment) for segment in segments],
            text=text,
            has_paste=bool(self._paste_chips) or self._has_literal_paste,
            raw_cli_prefix_typed=raw_trusted,
            edit_serial=self._edit_serial,
            generation=self._generation,
        )

    def restore_stash(self, stash: ConsoleDraftStash | None) -> None:
        """Restore draft text, reconstructed PasteChips, and bounded raw trust."""
        self._raw_cli_prefix_stage_one = False
        if stash is None:
            return
        rebuilt_spans: list[tuple[int, int, DraftSegmentOrigin, str | None]] = []
        if not stash.segments:
            rebuilt_text = stash.text
            rebuilt_chips: list[PasteChip] = []
            has_literal_paste = bool(stash.has_paste and stash.text)
            if has_literal_paste:
                rebuilt_spans.append((0, len(rebuilt_text), "paste", None))
        else:
            raw_entries: list[tuple[int, PasteChip] | None] = []
            text_parts: list[str] = []
            text_len = 0
            has_literal_paste = False
            for segment in stash.segments:
                if segment.origin == "literal" or segment.collapse_state in {
                    "literal",
                    "expanded",
                }:
                    seg_start = text_len
                    text_parts.append(segment.text)
                    text_len += len(segment.text)
                    if segment.origin != "literal":
                        has_literal_paste = True
                        rebuilt_spans.append(
                            (seg_start, text_len, segment.origin, segment.label)
                        )
                    raw_entries.append(None)
                else:
                    chip_origin: Literal["paste", "file"] = (
                        "file" if segment.origin == "inline_file" else "paste"
                    )
                    chip = PasteChip(
                        chip_id=self._next_chip_id(),
                        label=_clean_chip_label(segment.label, origin=chip_origin),
                        payload=segment.text,
                        char_count=len(segment.text),
                        line_count=segment.text.count("\n") + 1,
                        origin=chip_origin,
                        insert_anchor=text_len,
                        expanded=False,
                    )
                    raw_entries.append((text_len, chip))
            rebuilt_text = "".join(text_parts)
            rebuilt_chips = []
            for entry in raw_entries:
                if entry is None:
                    continue
                anchor, chip = entry
                if anchor == len(rebuilt_text):
                    chip = replace(chip, insert_anchor=None)
                rebuilt_chips.append(chip)

        self._text = rebuilt_text
        self._paste_chips = rebuilt_chips
        self._literal_segment_spans = rebuilt_spans
        self._cursor_loc = _offset_to_cursor_loc(rebuilt_text, len(rebuilt_text))
        non_empty_segments = [s for s in stash.segments if s.text]
        leading_is_literal_raw = (
            not non_empty_segments
            or (
                non_empty_segments[0].origin == "literal"
                and non_empty_segments[0].text.startswith("! ")
            )
        )
        self._raw_cli_prefix_typed = bool(
            stash.raw_cli_prefix_typed
            and rebuilt_text.startswith("! ")
            and not self._has_pre_prefix_chip(rebuilt_chips, rebuilt_text)
            and leading_is_literal_raw
        )
        self._has_literal_paste = has_literal_paste
        self._removed_chip_undo = None
        self._improvement_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        self._generation += 1

    def _canonical_cursor_index(self) -> int:
        """Map ``self._cursor_loc`` in ``self._text`` into canonical text offset."""
        buf_offset = _cursor_loc_to_offset(self._text, self._cursor_loc)
        shift = sum(
            len(chip.payload)
            for anchor, chip in self._ordered_chips()
            if anchor <= buf_offset
        )
        return buf_offset + shift

    def capture_improvement_snapshot(
        self,
        *,
        selection: DraftSelection = None,
        cursor_index: int | None = None,
    ) -> ComposerDraftSnapshot:
        """Capture an ADR-297 SHA-256-sealed snapshot of the current draft + chips."""
        segments = tuple(
            ComposerDraftSegmentSnapshot(
                text=segment.text,
                origin=segment.origin,
                collapse_state=segment.collapse_state,
                label=segment.label,
                generated_boundary=segment.generated_boundary,
                paste_block=segment.paste_block,
            )
            for segment in self._assemble_segments()
        )
        draft_length = sum(len(segment.text) for segment in segments)
        if cursor_index is None:
            resolved_cursor = self._canonical_cursor_index()
        else:
            if type(cursor_index) is not int:
                raise ComposerTransactionValidationError(
                    "Composer snapshot cursor must be an integer."
                )
            resolved_cursor = max(0, min(cursor_index, draft_length))
        fingerprint = _snapshot_fingerprint(
            segments=segments,
            cursor_index=resolved_cursor,
            selection=selection,
            edit_serial=self._edit_serial,
            generation=self._generation,
        )
        snapshot = ComposerDraftSnapshot(
            segments=segments,
            cursor_index=resolved_cursor,
            selection=selection,
            edit_serial=self._edit_serial,
            generation=self._generation,
            fingerprint=fingerprint,
        )
        validate_snapshot_shape(snapshot)
        return snapshot

    def project_for_model(
        self,
        snapshot: ComposerDraftSnapshot | None = None,
        *,
        request_nonce: str | None = None,
    ) -> ComposerModelProjection:
        """Build an opaque placeholder projection hiding ``origin=='file'`` chips."""
        target = (
            self.capture_improvement_snapshot()
            if snapshot is None
            else snapshot
        )
        validate_snapshot_shape(target)
        improvable_text = "".join(
            segment.text
            for segment in target.segments
            if segment.origin != "inline_file"
        )
        if request_nonce is None:
            nonce = secrets.token_hex(16)
            while nonce in improvable_text:
                nonce = secrets.token_hex(16)
        else:
            nonce = request_nonce
        return project_snapshot_with_secret(
            self._placeholder_secret, target, request_nonce=nonce
        )

    def _assert_live_snapshot(
        self,
        snapshot: ComposerDraftSnapshot,
        *,
        current_selection: DraftSelection = None,
        current_cursor_index: int | None = None,
    ) -> ComposerDraftSnapshot:
        """Validate shape and assert ``snapshot`` still matches live controller state."""
        validate_snapshot_shape(snapshot)
        live = self.capture_improvement_snapshot(
            selection=current_selection,
            cursor_index=current_cursor_index,
        )
        if (
            snapshot.edit_serial != live.edit_serial
            or snapshot.generation != live.generation
            or not hmac.compare_digest(snapshot.fingerprint, live.fingerprint)
        ):
            raise ComposerTransactionValidationError(
                "Composer snapshot is stale and cannot be applied."
            )
        return live

    def _apply_rebuilt_improvement(
        self,
        snapshot: ComposerDraftSnapshot,
        rebuilt_segments: Sequence[_DraftSegment],
    ) -> None:
        """Apply pre-validated rebuilt segments while preserving protected file chips."""
        prev_text = self._text
        prev_cursor = self._cursor_loc
        prev_chips = tuple(self._paste_chips)
        prev_literal_paste = self._has_literal_paste
        prev_literal_spans = tuple(self._literal_segment_spans)

        file_chips = [
            chip
            for _, chip in self._ordered_chips()
            if chip.origin == "file" and chip.payload
        ]
        file_idx = 0
        text_parts: list[str] = []
        staged_anchors: list[tuple[int, PasteChip]] = []
        text_offset = 0
        for segment in rebuilt_segments:
            if segment.origin != "inline_file":
                text_parts.append(segment.text)
                text_offset += len(segment.text)
            else:
                if file_idx >= len(file_chips):
                    raise ComposerTransactionValidationError(
                        "Protected file chip state does not match snapshot."
                    )
                staged_anchors.append((text_offset, file_chips[file_idx]))
                file_idx += 1
        if file_idx != len(file_chips):
            raise ComposerTransactionValidationError(
                "Protected file chip state does not match snapshot."
            )

        new_text = "".join(text_parts)
        new_chips = [
            replace(
                chip,
                insert_anchor=None if anchor == len(new_text) else anchor,
            )
            for anchor, chip in staged_anchors
        ]

        self._raw_cli_prefix_stage_one = False
        self._raw_cli_prefix_typed = False
        self._text = new_text
        self._paste_chips = new_chips
        self._cursor_loc = _offset_to_cursor_loc(new_text, len(new_text))
        self._removed_chip_undo = None
        self._has_literal_paste = False
        self._literal_segment_spans = []
        self._history_index = 0
        self._stashed_live_draft = None
        self._edit_serial += 1
        self._generation += 1
        self._improvement_undo = _ImprovementUndoState(
            snapshot=snapshot,
            text=prev_text,
            cursor_loc=prev_cursor,
            paste_chips=prev_chips,
            has_literal_paste=prev_literal_paste,
            literal_segment_spans=prev_literal_spans,
        )

    def apply_snapshot_improvement(
        self,
        snapshot: ComposerDraftSnapshot,
        rewritten_model_text: str,
        *,
        current_selection: DraftSelection = None,
        current_cursor_index: int | None = None,
    ) -> ComposerDraftSnapshot | None:
        """Validate ``snapshot`` + ``rewritten_model_text`` and apply if changed."""
        self._assert_live_snapshot(
            snapshot,
            current_selection=current_selection,
            current_cursor_index=current_cursor_index,
        )
        rebuilt_segments, source_projection = validate_apply_parts(
            self._placeholder_secret, snapshot, rewritten_model_text
        )
        if rewritten_model_text == source_projection:
            return None
        self._apply_rebuilt_improvement(snapshot, rebuilt_segments)
        return snapshot

    def replace_snapshot_as_paste(
        self,
        snapshot: ComposerDraftSnapshot,
        text: str,
        *,
        current_selection: DraftSelection = None,
        current_cursor_index: int | None = None,
        collapse_large_pastes_enabled: bool = True,
    ) -> ComposerDraftSnapshot | None:
        """Replace ``snapshot`` with replacement ``text`` using paste collapse rules."""
        validate_snapshot_shape(snapshot)
        if not isinstance(text, str):
            raise ComposerTransactionValidationError(
                "Prompt replacement text must be a string."
            )
        self._assert_live_snapshot(
            snapshot,
            current_selection=current_selection,
            current_cursor_index=current_cursor_index,
        )
        if not snapshot.segments and not text:
            return None

        prev_text = self._text
        prev_cursor = self._cursor_loc
        prev_chips = tuple(self._paste_chips)
        prev_literal_paste = self._has_literal_paste
        prev_literal_spans = tuple(self._literal_segment_spans)
        should_collapse = (
            bool(text)
            and collapse_large_pastes_enabled
            and len(text) > self.paste_collapse_threshold
        )
        self._raw_cli_prefix_stage_one = False
        self._raw_cli_prefix_typed = False
        if should_collapse:
            chip = PasteChip(
                chip_id=self._next_chip_id(),
                label="Pasted text",
                payload=text,
                char_count=len(text),
                line_count=text.count("\n") + 1,
                origin="paste",
                insert_anchor=0,
                expanded=False,
            )
            self._text = ""
            self._paste_chips = [chip]
            self._cursor_loc = (0, 0)
            self._has_literal_paste = False
            self._literal_segment_spans = []
        else:
            self._text = text
            self._paste_chips = []
            self._cursor_loc = _offset_to_cursor_loc(text, len(text))
            self._has_literal_paste = bool(text)
            self._literal_segment_spans = (
                [(0, len(text), "paste", None)] if text else []
            )
        self._removed_chip_undo = None
        self._history_index = 0
        self._stashed_live_draft = None
        self._edit_serial += 1
        self._generation += 1
        self._improvement_undo = _ImprovementUndoState(
            snapshot=snapshot,
            text=prev_text,
            cursor_loc=prev_cursor,
            paste_chips=prev_chips,
            has_literal_paste=prev_literal_paste,
            literal_segment_spans=prev_literal_spans,
        )
        return snapshot

    def apply_improvement(
        self,
        *,
        expected_snapshot: ComposerDraftSnapshot,
        expected_projection: ComposerModelProjection,
        improved_text: str,
        current_cursor_index: int | None = None,
    ) -> ComposerDraftSnapshot:
        """Validate snapshot, projection, and placeholders fail-closed, then apply."""
        validate_projection_shape(expected_projection)
        live = self._assert_live_snapshot(
            expected_snapshot,
            current_selection=expected_snapshot.selection,
            current_cursor_index=current_cursor_index,
        )

        expected_proj_check = project_snapshot_with_secret(
            self._placeholder_secret,
            expected_snapshot,
            request_nonce=expected_projection.placeholder_nonce,
        )
        if expected_proj_check != expected_projection:
            raise ComposerTransactionValidationError(
                "Composer model projection does not match snapshot state."
            )

        rebuilt_segments, source_projection = validate_apply_parts(
            self._placeholder_secret, expected_snapshot, improved_text
        )
        if expected_projection.placeholder_ids:
            found_tokens = tuple(
                _PLACEHOLDER_CANDIDATE_PATTERN.findall(improved_text)
            )
            if found_tokens != expected_projection.placeholder_ids:
                raise ComposerTransactionValidationError(
                    "Protected placeholders do not match expected projection tokens."
                )

        if improved_text == source_projection:
            return live

        self._apply_rebuilt_improvement(expected_snapshot, rebuilt_segments)
        return self.capture_improvement_snapshot()

    def undo_improvement(self) -> ComposerDraftSnapshot | None:
        """Restore the exact pre-improvement state and return the live snapshot."""
        if self._improvement_undo is None:
            return None
        undo_state = self._improvement_undo
        self._improvement_undo = None
        self._raw_cli_prefix_stage_one = False
        self._raw_cli_prefix_typed = False
        self._text = undo_state.text
        self._cursor_loc = _clamp_cursor_loc(undo_state.text, undo_state.cursor_loc)
        self._paste_chips = list(undo_state.paste_chips)
        self._removed_chip_undo = None
        self._has_literal_paste = undo_state.has_literal_paste
        self._literal_segment_spans = list(undo_state.literal_segment_spans)
        self._history_index = 0
        self._stashed_live_draft = None
        self._edit_serial = undo_state.snapshot.edit_serial
        self._generation += 1
        return self.capture_improvement_snapshot(
            selection=undo_state.snapshot.selection,
            cursor_index=undo_state.snapshot.cursor_index,
        )

    @staticmethod
    def _snapshot_review_text(snapshot: ComposerDraftSnapshot) -> str:
        """Render before/after review text without revealing protected file bytes."""
        parts: list[str] = []
        for segment in snapshot.segments:
            if segment.origin == "inline_file":
                label = (segment.label or "attached file").strip()
                parts.append(f"[Protected content: {label}]")
            else:
                parts.append(segment.text)
        return "".join(parts)

    def improvement_comparison(self) -> tuple[str, str] | None:
        """Return redacted before/after comparison text for the active improvement."""
        if self._improvement_undo is None:
            return None
        before = self._improvement_undo.snapshot
        after = self.capture_improvement_snapshot()
        return (
            self._snapshot_review_text(before),
            self._snapshot_review_text(after),
        )

    def _history_entries(self) -> tuple[str, ...]:
        history = self._history
        if history is None:
            return ()
        entry_texts = getattr(history, "entry_texts", None)
        if callable(entry_texts):
            return tuple(entry_texts())
        return tuple(str(item) for item in history)

    def _history_complete(self, prefix: str) -> str | None:
        history = self._history
        if history is None or not prefix:
            return None
        complete_fn = getattr(history, "complete", None)
        if callable(complete_fn):
            return complete_fn(prefix)
        for text in reversed(self._history_entries()):
            if text.startswith(prefix) and text != prefix:
                return text
        return None

    def recall_history(
        self,
        direction: Literal[-1, 1],
        *,
        multiline: bool,
        explicit_chord: bool,
        current_cursor: tuple[int, int],
    ) -> HistoryRecallResult | None:
        """Walk prompt history safely, protecting multiline drafts from plain Up."""
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        entries = self._history_entries()
        if not entries and self._history_index == 0:
            return None

        if direction < 0:
            if not explicit_chord and not (
                self._text == "" or (not multiline and current_cursor[0] == 0)
            ):
                return None
            new_index = max(-len(entries), self._history_index - 1)
            if new_index == self._history_index:
                return None
            if self._history_index == 0:
                self._stashed_live_draft = (
                    self._text,
                    current_cursor,
                    tuple(self._paste_chips),
                    self._raw_cli_prefix_typed,
                )
                stash_fn = getattr(self._history, "stash_draft", None)
                if callable(stash_fn):
                    stash_fn(self._text)
            recalled_text = entries[new_index]
            recalled_cursor = _offset_to_cursor_loc(recalled_text, len(recalled_text))
            self._history_index = new_index
            self._text = recalled_text
            self._cursor_loc = recalled_cursor
            self._paste_chips = []
            self._removed_chip_undo = None
            self._has_literal_paste = False
            self._literal_segment_spans = []
            self._improvement_undo = None
            self._raw_cli_prefix_stage_one = False
            self._raw_cli_prefix_typed = False
            self._edit_serial += 1
            self._generation += 1
            return HistoryRecallResult(
                text=recalled_text,
                cursor_loc=recalled_cursor,
                paste_chips=(),
                history_index=new_index,
                restored_live_draft=False,
            )

        # direction == 1 (newer)
        if self._history_index >= 0:
            return None
        last_row = self._text.count("\n")
        if not explicit_chord and not (
            self._text == "" or (not multiline and current_cursor[0] >= last_row)
        ):
            return None

        new_index = min(0, self._history_index + 1)
        if new_index == self._history_index:
            return None
        self._history_index = new_index
        self._removed_chip_undo = None
        self._has_literal_paste = False
        self._literal_segment_spans = []
        self._improvement_undo = None
        self._raw_cli_prefix_stage_one = False
        self._raw_cli_prefix_typed = False
        self._edit_serial += 1
        self._generation += 1

        if new_index == 0:
            if self._stashed_live_draft is not None:
                stashed_text, stashed_cursor, stashed_chips, _ = (
                    self._stashed_live_draft
                )
            else:
                stashed_text, stashed_cursor, stashed_chips = ("", (0, 0), ())
            self._stashed_live_draft = None
            restored_cursor = _clamp_cursor_loc(stashed_text, stashed_cursor)
            self._text = stashed_text
            self._cursor_loc = restored_cursor
            self._paste_chips = list(stashed_chips)
            return HistoryRecallResult(
                text=stashed_text,
                cursor_loc=restored_cursor,
                paste_chips=tuple(stashed_chips),
                history_index=0,
                restored_live_draft=True,
            )

        recalled_text = entries[new_index]
        recalled_cursor = _offset_to_cursor_loc(recalled_text, len(recalled_text))
        self._text = recalled_text
        self._cursor_loc = recalled_cursor
        self._paste_chips = []
        return HistoryRecallResult(
            text=recalled_text,
            cursor_loc=recalled_cursor,
            paste_chips=(),
            history_index=new_index,
            restored_live_draft=False,
        )

    def ghost_suffix(
        self,
        current_text: str | None = None,
        *,
        cursor_at_end: bool = True,
    ) -> str:
        """Return the most recent history suffix for a single-line non-raw prefix."""
        if (
            self._history is None
            or self._history_index != 0
            or not cursor_at_end
            or self._paste_chips
        ):
            return ""
        if current_text is None:
            text = self._text
            if (
                self._raw_cli_prefix_typed
                or self._cursor_loc != _offset_to_cursor_loc(text, len(text))
            ):
                return ""
        else:
            text = current_text
        if (
            not text
            or "\n" in text
            or "\r" in text
            or text.startswith("/")
            or text.startswith("! ")
        ):
            return ""
        match = self._history_complete(text)
        if match is None:
            return ""
        return match[len(text) :]

    def deck_tray_paste_chips(self) -> tuple[PasteChipProjection, ...]:
        """Return Deck Tray projections for all currently staged paste/file chips."""
        return tuple(chip.to_deck_tray_projection() for chip in self._paste_chips)

    def _buffer_offset_for_canonical(self, canon_offset: int) -> tuple[int, int]:
        """Map canonical offset -> ``(clamped_buffer_offset, snapped_canonical_offset)``."""
        buf_cursor = 0
        canon_cursor = 0
        for anchor, chip in self._ordered_chips():
            if anchor > buf_cursor:
                seg_len = anchor - buf_cursor
                if canon_offset <= canon_cursor + seg_len:
                    delta = max(0, canon_offset - canon_cursor)
                    return (buf_cursor + delta, canon_cursor + delta)
                canon_cursor += seg_len
                buf_cursor = anchor
            chip_len = len(chip.payload)
            if canon_offset < canon_cursor + chip_len:
                if (canon_offset - canon_cursor) * 2 < chip_len:
                    return (anchor, canon_cursor)
                return (anchor, canon_cursor + chip_len)
            canon_cursor += chip_len
            if canon_offset == canon_cursor:
                return (anchor, canon_cursor)
        tail_delta = max(
            0, min(canon_offset - canon_cursor, len(self._text) - buf_cursor)
        )
        return (buf_cursor + tail_delta, canon_cursor + tail_delta)

    def commit_captured_prefix(self, stash: ConsoleDraftStash) -> bool:
        """Consume only the exact captured prefix revision after admission."""
        current = self.canonical_text()
        if (
            self._generation != stash.generation
            or not current.startswith(stash.text)
            or (current == stash.text and self._edit_serial != stash.edit_serial)
        ):
            return False
        remaining = len(stash.text)
        kept: list[_DraftSegment] = []
        for segment in self._assemble_segments():
            if remaining >= len(segment.text):
                remaining -= len(segment.text)
                continue
            if remaining:
                kept.append(replace(segment, text=segment.text[remaining:]))
                remaining = 0
            else:
                kept.append(replace(segment))
        if remaining:
            return False
        self.spend_captured_draft(stash)
        self.restore_stash(self.build_stash_from_segments(kept))
        return True

    def prepend_stashed_segments(self, stash: ConsoleDraftStash) -> None:
        """Prepend a rejected send's stash ahead of any newly authored segments."""
        existing_text = self.canonical_text()
        existing_segments = self._assemble_segments()
        restore_raw_trust = (
            stash.raw_cli_prefix_typed
            and not existing_text
            and all(seg.collapse_state == "literal" for seg in stash.segments)
        )
        combined = [replace(seg) for seg in stash.segments] + existing_segments
        combined_text = "".join(seg.text for seg in combined)
        self.restore_stash(
            self.build_stash_from_segments(
                combined,
                raw_cli_prefix_typed=restore_raw_trust
                and combined_text.startswith("! "),
            )
        )

    def apply_literal_insert(
        self,
        text: str,
        buf_offset: int,
        *,
        cursor_canon: int,
        mark_literal_paste: bool = False,
    ) -> int | None:
        """Splice literal text while preserving chip boundary cursor side."""
        pre_canon_starts = (
            {c.chip_id: start for start, _end, c in self.chip_canonical_spans()}
            if self._paste_chips
            else None
        )
        new_text = self._text[:buf_offset] + text + self._text[buf_offset:]
        self._adjust_anchors_for_text_edit(
            self._text, new_text, cursor_canon=cursor_canon
        )
        self._adjust_literal_spans_for_edit(
            buf_offset, buf_offset, buf_offset + len(text)
        )
        self._text = new_text
        new_buf_offset = buf_offset + len(text)
        self._cursor_loc = _offset_to_cursor_loc(new_text, new_buf_offset)
        if mark_literal_paste:
            self._has_literal_paste = True
            self._record_literal_span(buf_offset, new_buf_offset, "paste", None)
        if pre_canon_starts is not None and self._paste_chips:
            new_len = len(new_text)
            shift = sum(
                len(chip.payload)
                for chip in self._paste_chips
                if (
                    (anchor := self._resolved_chip_anchor(chip, new_len)) < new_buf_offset
                    or (
                        anchor == new_buf_offset
                        and pre_canon_starts.get(chip.chip_id, cursor_canon + 1)
                        < cursor_canon
                    )
                )
            )
            return new_buf_offset + shift
        return None

    def delete_selected_range(
        self, start_loc: tuple[int, int], end_loc: tuple[int, int]
    ) -> int:
        """Delete an editor selection span from controller state and return start offset."""
        s_loc, e_loc = sorted((start_loc, end_loc))
        start_off = _cursor_loc_to_offset(self._text, s_loc)
        end_off = _cursor_loc_to_offset(self._text, e_loc)
        new_text = self._text[:start_off] + self._text[end_off:]
        self._adjust_anchors_for_text_edit(self._text, new_text)
        self._adjust_literal_spans_for_edit(start_off, end_off, start_off)
        self._text = new_text
        self._cursor_loc = _offset_to_cursor_loc(new_text, start_off)
        return start_off

    def word_left_span(self, canon_cursor: int) -> tuple[int, int] | None:
        """Return ``(start, end)`` canonical deletion span for ``Ctrl+W``, or ``None``."""
        if canon_cursor <= 0:
            return None
        full = self.canonical_text()
        chip_ranges = [(s, e) for s, e, _ in self.chip_canonical_spans()]

        def inside_chip(idx: int) -> bool:
            return any(s <= idx < e for s, e in chip_ranges)

        start = canon_cursor
        while start > 0 and full[start - 1].isspace() and not inside_chip(start - 1):
            start -= 1
        if start > 0 and inside_chip(start - 1):
            start = min(s for s, e in chip_ranges if s <= start - 1 < e)
        else:
            while (
                start > 0
                and not full[start - 1].isspace()
                and not inside_chip(start - 1)
            ):
                start -= 1
        if start == canon_cursor:
            return None
        return (start, canon_cursor)

    def delete_canonical_span(self, start: int, end: int) -> int:
        """Delete ``[start, end)`` across segments and return snapped cursor offset."""
        if start >= end:
            return start
        pos = 0
        new_segments: list[_DraftSegment] = []
        for seg in self._assemble_segments():
            seg_start = pos
            seg_end = pos + len(seg.text)
            pos = seg_end
            if seg_end <= start or seg_start >= end:
                new_segments.append(seg)
                continue
            if seg.collapse_state == "collapsed":
                continue
            kept = (
                seg.text[: max(0, start - seg_start)]
                + seg.text[max(0, end - seg_start) :]
            )
            if kept:
                new_segments.append(replace(seg, text=kept, generated_boundary=False))
        self.restore_stash(self.build_stash_from_segments(new_segments))
        buf_off, snapped = self._buffer_offset_for_canonical(start)
        self._cursor_loc = _offset_to_cursor_loc(self._text, buf_off)
        return snapped

    def make_history_snapshot(
        self,
        cursor_canon: int,
        *,
        recollapse_threshold: int,
        structured_segment_cap: int,
    ) -> _DraftHistorySnapshot:
        """Serialize current draft + bounded structured segments for undo/redo."""
        snap = self.capture_improvement_snapshot()
        text = "".join(seg.text for seg in snap.segments)
        cursor_idx = max(0, min(cursor_canon, len(text)))
        segments = None
        if (
            len(text) <= recollapse_threshold
            and len(snap.segments) <= structured_segment_cap
        ):
            segments = snap.segments
        return _DraftHistorySnapshot(
            text=text,
            cursor_index=cursor_idx,
            segments=segments,
        )

    def apply_history_snapshot_state(
        self,
        snapshot: _DraftHistorySnapshot,
        *,
        recollapse_threshold: int,
        structured_segment_cap: int,
    ) -> int:
        """Restore ``snapshot`` into controller state and return canonical caret offset."""
        self._raw_cli_prefix_stage_one = False
        self._raw_cli_prefix_typed = False
        self._removed_chip_undo = None
        text_length = len(snapshot.text)
        raw_cursor = max(0, min(snapshot.cursor_index, text_length))

        if snapshot.segments is not None and history_entry_is_valid(
            snapshot, structured_segment_cap=structured_segment_cap
        ):
            self.restore_stash(self.build_stash_from_segments(snapshot.segments))
            buf_off, snapped = self._buffer_offset_for_canonical(raw_cursor)
            self._cursor_loc = _offset_to_cursor_loc(self._text, buf_off)
            return snapped
        if not snapshot.text:
            self.load_text("", preserve_edit_serial=True)
            return 0
        if text_length > recollapse_threshold:
            chip = PasteChip(
                chip_id=self._next_chip_id(),
                label="Pasted text",
                payload=snapshot.text,
                char_count=text_length,
                line_count=snapshot.text.count("\n") + 1,
                origin="paste",
                insert_anchor=0,
                expanded=False,
            )
            self.load_text(
                "", cursor_loc=(0, 0), paste_chips=[chip], preserve_edit_serial=True
            )
            return 0 if raw_cursor * 2 < text_length else text_length
        cursor_loc = _offset_to_cursor_loc(snapshot.text, raw_cursor)
        self.load_text(snapshot.text, cursor_loc=cursor_loc, preserve_edit_serial=True)
        return raw_cursor
