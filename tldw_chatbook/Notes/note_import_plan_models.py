"""Immutable domain vocabulary for one-time Database Notes import plans.

The records in this module describe a read-only preview. They deliberately carry
no receipt fingerprints and no persistence services. The one piece of behavior
here is :func:`rewrite_wikilinks`, a pure text transform over one payload that
both the parser and the executor need and that therefore cannot live in either.
Generic dataclass serialization such as :func:`dataclasses.asdict` is not safe
for logs; use :meth:`NoteImportPlan.to_diagnostic` for the supported redacted
projection.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import TypeVar
from unicodedata import normalize


class ImportClassification(str, Enum):
    """Planner classification for one discovered source."""

    NEW = "new"
    UNCHANGED_REPEAT = "unchanged_repeat"
    CHANGED_REPEAT = "changed_repeat"
    UNCERTAIN_MATCH = "uncertain_match"
    UNSUPPORTED = "unsupported"
    # task-32130 / task-32129: an empty file, an application config file and an
    # Obsidian vault's own config, trash or templates are neither unsafe nor
    # unsupported; reporting them as FAILED was dishonest.
    SKIPPED = "skipped"
    EMPTY = "empty"
    FAILED = "failed"


NON_IMPORTABLE_CLASSIFICATIONS = frozenset(
    {
        ImportClassification.UNSUPPORTED,
        ImportClassification.SKIPPED,
        ImportClassification.EMPTY,
        ImportClassification.FAILED,
    }
)
"""Classifications that carry no payload and may only be skipped."""

REVIEW_CLASSIFICATION_ORDER = (
    ImportClassification.NEW,
    ImportClassification.UNCHANGED_REPEAT,
    ImportClassification.CHANGED_REPEAT,
    ImportClassification.UNCERTAIN_MATCH,
    ImportClassification.UNSUPPORTED,
    ImportClassification.SKIPPED,
    ImportClassification.EMPTY,
    ImportClassification.FAILED,
)
"""The order the review groups its rows in.

Paging follows this order (task-32250), so a group's rows are contiguous and
a page shows at most one group's boundary instead of a different slice of
three groups per page. The canvas renders in the same order, from the same
sequence, because two orders would put a heading over the wrong rows.
"""


class ImportAction(str, Enum):
    """Action an approved preview item may request from a later executor."""

    SKIP = "skip"
    CREATE_NEW = "create_new"
    UPDATE_EXISTING = "update_existing"


class ImportSourceKind(str, Enum):
    """How a discovered file entered the import selection."""

    SELECTED_FILE = "selected_file"
    DIRECTORY_MEMBER = "directory_member"


class ImportMatchKind(str, Enum):
    """Confidence attached to a best-effort existing-note match."""

    EXACT = "exact"
    UNCERTAIN = "uncertain"
    USER_CONFIRMED = "user_confirmed"


class RootCollisionChoice(str, Enum):
    """Explicit resolution for a colliding imported root label."""

    USE_EXISTING = "use_existing"
    UNIQUE_SIBLING = "unique_sibling"
    RENAMED_ROOT = "renamed_root"


MAX_IMPORT_REASON_LENGTH = 1_024
"""Absolute safety ceiling for a public import-preview reason."""

MAX_IMPORT_DEPTH = 64
"""Absolute recursion-safe ceiling for one import discovery walk."""

MAX_IMPORT_FILES = 10_000
MAX_IMPORT_FILE_BYTES = 64 * 1024 * 1024
MAX_IMPORT_TOTAL_BYTES = 512 * 1024 * 1024
MAX_IMPORT_ENTRIES = 100_000
MAX_IMPORT_NOTES_PER_FILE = 10_000
MAX_IMPORT_KEYWORDS_PER_NOTE = 1_000
"""Absolute resource ceilings for one bounded import preview."""

MAX_IMPORT_TITLE_LENGTH = 4_096
MAX_IMPORT_TEMPLATE_NAME_LENGTH = 1_024
MAX_IMPORT_KEYWORD_LENGTH = 512
"""Absolute scalar lengths for parsed note metadata."""

MAX_IMPORT_ITEM_ID_LENGTH = 256
"""Absolute length ceiling for opaque preview item identifiers."""

#: A fence with no closer runs to end of file (CommonMark), so its
#: alternative ends at ``\Z``; an unpaired inline backtick is literal text and
#: still needs its closer (PR #2549 review, finding 8).
_CODE_SPAN = r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|``[\s\S]*?``|`[^`\n]*`"

_NOTE_LINK_TAIL = r"(?P<link>\(note://[^()\s]*\))?"
"""The stored note-link target that follows a rewritten wikilink.

Matching it as part of the link is what keeps a re-import from stacking a
second `(note://…)` onto a body this importer already wrote (task-32263).
"""

WIKILINK_SCAN = re.compile(
    rf"(?P<code>{_CODE_SPAN})"
    r"|(?<!!)\[\[(?P<target>[^\[\]|#^]+)(?:[#^][^\[\]|]*)?"
    rf"(?:\|(?P<alias>[^\[\]]*))?\]\]{_NOTE_LINK_TAIL}"
)
"""One code span, or one non-embedded `[[target]]`/`[[target|alias]]`.

The single definition of the Obsidian link grammar: the parser records targets
with it and the executor rewrites the same spans with it. Code spans are matched
FIRST and on purpose -- a `[[Target]]` inside a fenced block or backticks is
sample text, and rewriting it would corrupt the note.
"""

EMBED_SCAN = re.compile(rf"(?P<code>{_CODE_SPAN})" r"|!\[\[(?P<target>[^\[\]]+)\]\]")
"""One code span, or one Obsidian embed ``![[target]]``.

The mirror of :data:`WIKILINK_SCAN`, whose ``(?<!!)`` deliberately refuses
these: an embed asks Obsidian to render another file INSIDE the note, and
nothing in Chatbook can do that, so the executor leaves the span exactly as
the author wrote it and Preview prints it as literal text (task-32618).
Code spans are matched first for the same reason they are there: an embed
inside a fenced block is sample text, not an embed.
"""


def embedded_file_count(text: str) -> int:
    """Count the ``![[…]]`` embeds one note body will show as literal text.

    Args:
        text: The parsed note body.

    Returns:
        How many embeds survive the import as text rather than as the file
        they point at. Embeds inside code spans are sample text and excluded.
    """
    return sum(match.group("code") is None for match in EMBED_SCAN.finditer(text))


NOTE_LINK_SCAN = re.compile(
    rf"(?P<code>{_CODE_SPAN})"
    r"|\[\[(?P<target>[^\[\]|#^]+)(?:[#^][^\[\]|]*)?"
    r"(?:\|(?P<alias>[^\[\]]*))?\]\]\((?P<uri>note://[^()\s]*)\)"
)
"""One stored note link, as :func:`rewrite_wikilinks` writes it."""


def wikilink_target(match: re.Match[str]) -> str | None:
    """Return the link target of one scan match, or None for a code span.

    Args:
        match: One ``WIKILINK_SCAN`` match, which is either a code span or a
            non-embedded ``[[target]]``.

    Returns:
        The trimmed link target, or ``None`` when the match is a code span or
        the target is blank.
    """
    if match.group("code") is not None:
        return None
    return (match.group("target") or "").strip() or None


def wikilink_key(target: str) -> str:
    """Return the comparable form of one link target or vault-relative path.

    Args:
        target: A link target as the author wrote it, or a vault-relative
            path to compare one against.

    Returns:
        The NFC-normalized, case-folded key, without surrounding whitespace
        or leading/trailing ``/``.
    """
    return normalize("NFC", target).strip().strip("/").casefold()


def rewrite_wikilinks(
    payload: ParsedNotePayload,
    note_ids: Mapping[str, str],
    *,
    titles: Mapping[str, str] | None = None,
) -> ParsedNotePayload:
    """Return `payload` with resolvable `[[links]]` rewritten as note links.

    A target with no entry in `note_ids` — a note outside the batch, an
    attachment, a heading-only link — is left exactly as the author wrote it, and
    so is anything inside a code span.

    task-32263 (display-text links, decided by the user): the link stays a
    `[[wikilink]]` and carries its `(note://<id>)` target behind it. That one
    form does four jobs at once — the reader sees the linked note's TITLE, the
    stored body round-trips through this module's own parser, an exported file
    is still a working Obsidian link, and ``get_notes_linking_to``'s
    ``%(note://<id>)%`` probe still finds it. The `[[target|title]]` alias
    spelling is used rather than replacing the target, because the target is
    what resolves the link in Obsidian and two notes can share a title.

    Args:
        payload: One parsed note, whose `wikilinks` licence the rewrite.
        note_ids: Comparable link keys mapped to the note id each will get.
        titles: Optional link keys mapped to the title the created note will
            carry. A title that differs from the text the author wrote becomes
            the link's display alias; the author's own alias always wins.

    Returns:
        The same payload when nothing resolves, else a copy with linked content.
    """
    if not payload.wikilinks or not note_ids:
        return payload

    # The grammar already excludes `[` and `]` from a target and an alias, so
    # neither can close the link early -- except through a trailing backslash,
    # which would escape the `]` and let the link swallow the text after it.
    # An escaped backslash renders the same.
    def _safe(value: str) -> str:
        return value.replace("\\", "\\\\")

    def _link(match: re.Match[str]) -> str:
        target = wikilink_target(match)
        if target is None:
            return match.group(0)
        key = wikilink_key(target)
        note_id = note_ids.get(key)
        if note_id is None:
            return match.group(0)
        alias = (match.group("alias") or "").strip()
        title = ((titles or {}).get(key) or "").strip()
        label = alias or (title if title and title != target else "")
        inner = f"{_safe(target)}|{_safe(label)}" if label else _safe(target)
        return f"[[{inner}]](note://{note_id})"

    content = WIKILINK_SCAN.sub(_link, payload.content)
    return payload if content == payload.content else replace(payload, content=content)


def wikilink_only(text: str) -> str:
    """Return `text` with every link reduced to the bare `[[target]]` spelling.

    The importer stores a resolved link as `[[target|title]](note://<id>)`
    while the file on disk still says `[[target]]`, so comparing a stored note
    to its own source reports every line carrying a link as changed. Reducing
    BOTH sides to one spelling first is what gives that comparison a single
    basis (task-32262 AC#2). Code spans are left exactly as written, the same
    way the rewrite leaves them.

    Args:
        text: A stored note body or a raw source body.

    Returns:
        The same text with `[[t|a]](note://id)`, `[[t|a]]` and `[[t]]` alike
        written as `[[t]]`.
    """

    def _bare(match: re.Match[str]) -> str:
        target = wikilink_target(match)
        return match.group(0) if target is None else f"[[{target}]]"

    return WIKILINK_SCAN.sub(_bare, text)


def bare_wikilink_titles(content: str) -> list[str]:
    """Return the titles a body names through bare ``[[Title]]`` links.

    TASK-34000.11 (AC#2): a typed ``[[Title]]`` or ``[[Title|alias]]`` is an
    identity the body does not carry, so the edge writer resolves the title
    at write time (the TASK-32263 ruling: never at render time). This is the
    pure half: which titles the body names.

    Args:
        content: One note body.

    Returns:
        Each bare target (no ``(note://…)`` tail), trimmed, outside code
        spans, de-duplicated as written in first-seen order. An alias is
        ignored (the target is the title); a ``#heading`` or ``^block``
        suffix is already outside the target group; an embed ``![[…]]`` is
        not a link.
    """
    if not content or "[[" not in content:
        return []
    seen: dict[str, None] = {}
    for match in WIKILINK_SCAN.finditer(content):
        if match.group("code") is not None or match.group("link"):
            continue
        target = (match.group("target") or "").strip()
        if target:
            seen.setdefault(target, None)
    return list(seen)


def wikilink_completion_context(
    text: str, cursor: tuple[int, int]
) -> tuple[str, tuple[int, int]] | None:
    """Return the ``[[`` completion the caret is inside, or ``None``.

    Pure detection for the Library Notes ``[[`` picker (TASK-34000.11 AC#1).
    Only the caret's own line is read for the opener; the lines above decide
    whether the caret sits inside an open fence.

    Args:
        text: The whole body.
        cursor: ``(row, column)`` as ``TextArea.cursor_location`` reports it.

    Returns:
        ``(query, start)`` -- the text between ``[[`` and the caret (may be
        empty) and the ``(row, column)`` of the opener's first ``[`` -- when
        the nearest ``[[`` before the caret has no ``]``, ``|`` or ``[``
        between it and the caret and is not an embed (``![[``); ``None``
        when there is no such opener, when it sits inside backticks on that
        line (an odd count of `` ` `` before it), inside an open fence (an
        odd count of lines starting with ``` ``` ``` above the caret row), or
        inside a CLOSED link -- the rest of the caret's line carries ``]]``
        before any ``[[`` (final fix round, C-1: a caret parked inside
        ``[[Title]]`` or ``[[Title]](note://id)`` by Home/Right/a click is
        not a completion, so navigation keys alone can never rewrite the
        link to another note). Never raises for an out-of-range caret.
    """
    if not text or "[[" not in text:
        return None
    lines = text.split("\n")
    row, column = cursor
    if row < 0 or row >= len(lines):
        return None
    line = lines[row]
    column = max(0, min(column, len(line)))
    if sum(1 for above in lines[:row] if above.startswith("```")) % 2 == 1:
        return None
    head = line[:column]
    start = head.rfind("[[")
    if start < 0:
        return None
    query = head[start + 2 :]
    if any(ch in query for ch in "[]|"):
        return None
    if start > 0 and head[start - 1] == "!":
        return None
    if head[:start].count("`") % 2 == 1:
        return None
    tail = line[column:]
    closer = tail.find("]]")
    if closer >= 0:
        opener = tail.find("[[")
        if opener < 0 or closer < opener:
            return None
    return query, (row, start)


def stored_note_link(title: str, note_id: str) -> str:
    """Return the stored link form the ``[[`` picker inserts for one note.

    Args:
        title: The chosen note's title, as it is.
        note_id: Its identity.

    Returns:
        ``[[<inner>]](note://<note_id>)`` where ``inner`` is the title with
        ``\\`` doubled and every ``[``/``]`` turned into ``(``/``)`` and
        ``|``/``#``/``^`` into ``-``, so the result always parses back as ONE
        :data:`WIKILINK_SCAN` match whose tail carries the identity (Review
        Focus 5: never a half-link that swallows the text after it). A blank
        title becomes ``Untitled`` so the link still has a target.
    """
    inner = (
        title.replace("\\", "\\\\")
        .replace("[", "(")
        .replace("]", ")")
        .replace("|", "-")
        .replace("#", "-")
        .replace("^", "-")
        .strip()
    )
    if not inner:
        inner = "Untitled"
    return f"[[{inner}]](note://{note_id})"


def note_link_entries(body: str) -> tuple[tuple[str, str], ...]:
    """Return the stored note links a body carries, as ``(label, note_id)``.

    The Preview's Enter-follows-link action reads these (TASK-34000.11
    sharper AC#3): links inside a Textual ``Markdown`` are click meta on
    text, not focusable widgets, so the keyboard path lists them.

    Args:
        body: One note body as it is stored.

    Returns:
        Every :data:`NOTE_LINK_SCAN` match outside code spans, in document
        order, de-duplicated by id (the first label wins); the label is the
        alias when present, else the target, each trimmed.
    """
    if not body or "note://" not in body:
        return ()
    seen: dict[str, str] = {}
    for match in NOTE_LINK_SCAN.finditer(body):
        if match.group("code") is not None:
            continue
        note_id = match.group("uri")[len("note://") :]
        if not note_id or note_id in seen:
            continue
        label = (match.group("alias") or "").strip() or (match.group("target") or "").strip()
        seen[note_id] = label
    return tuple((label, note_id) for note_id, label in seen.items())


def render_note_links(text: str) -> str:
    """Return `text` with stored note links shown as their display text.

    Preview renders Markdown, and the stored `[[Title]](note://<id>)` form is
    not Markdown link syntax -- without this it would print verbatim, machine
    identifier and all. Code spans keep whatever they contain (task-32263).

    Args:
        text: One note body as it is stored.

    Returns:
        The body with each note link reduced to `[display text](note://<id>)`.
    """
    if "note://" not in text:
        return text

    def _render(match: re.Match[str]) -> str:
        if match.group("code") is not None:
            return match.group(0)
        label = (match.group("alias") or "").strip() or match.group("target").strip()
        return f"[{label}]({match.group('uri')})"

    return NOTE_LINK_SCAN.sub(_render, text)


_EnumT = TypeVar("_EnumT", bound=Enum)


def _as_tuple(values: object, *, field_name: str) -> tuple[object, ...]:
    """Copy a caller-owned collection into a tuple."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a collection, not text.")
    try:
        return tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(f"{field_name} must be a collection.") from error


def _enum_tuple(
    values: object,
    enum_type: type[_EnumT],
    *,
    field_name: str,
) -> tuple[_EnumT, ...]:
    copied = _as_tuple(values, field_name=field_name)
    if not all(isinstance(value, enum_type) for value in copied):
        raise ValueError(f"{field_name} contains an invalid value.")
    return copied  # type: ignore[return-value]


def _validate_folder_segment(segment: str, *, field_name: str) -> None:
    if (
        not isinstance(segment, str)
        or not segment.strip()
        or segment != segment.strip()
        or segment in {".", ".."}
        or "/" in segment
        or "\\" in segment
        or "\x00" in segment
    ):
        raise ValueError(f"{field_name} contains an invalid folder segment.")


def _validate_import_item_id(value: object) -> str:
    """Return one bounded opaque preview identifier or fail closed."""
    if not isinstance(value, str):
        raise TypeError("item_id must be text.")
    if (
        not value
        or len(value) > MAX_IMPORT_ITEM_ID_LENGTH
        or not value.isascii()
        or any(not (character.isalnum() or character in "-_.:") for character in value)
    ):
        raise ValueError("item_id must be a safe opaque item identifier.")
    return value


class OmittedNoteLanguage(Enum):
    """Legacy import omission, distinct from an explicit portable null."""

    UNSET = "omitted"


@dataclass(frozen=True, slots=True)
class ParsedNotePayload:
    """One parsed note produced by a source file."""

    title: str = field(repr=False)
    content: str = field(repr=False)
    keywords: tuple[str, ...] = field(default=(), repr=False)
    template_name: str | None = field(default=None, repr=False)
    wikilinks: tuple[str, ...] = field(default=(), repr=False)
    """Obsidian ``[[target]]`` names found in ``content``, in first-use order.

    Only an Obsidian-mode parse fills this; it is the executor's sole licence to
    rewrite links, so an ordinary import that happens to contain ``[[…]]`` text
    keeps it literal.
    """
    unimported_frontmatter_keys: tuple[str, ...] = field(default=(), repr=False)
    """Frontmatter property names this import reads but does not keep.

    Obsidian-mode strips the leading YAML block and takes ``title``, ``tags``
    and ``aliases`` from it; every other property is dropped. task-32262: the
    review has to say so, because the note's own file no longer carries them
    once it lives in the Library database.
    """

    content_language: str | None | OmittedNoteLanguage = field(
        default=OmittedNoteLanguage.UNSET, repr=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not isinstance(self.content, str):
            raise TypeError("Parsed note title and content must be text.")
        if not self.title.strip() or not self.content.strip():
            raise ValueError("Parsed note title and content must be non-blank.")
        if len(self.title) > MAX_IMPORT_TITLE_LENGTH:
            raise ValueError("Parsed note title exceeds its absolute safety ceiling.")
        if self.content_language is not OmittedNoteLanguage.UNSET and (
            self.content_language is not None
            and (
                not isinstance(self.content_language, str)
                or not 1 <= len(self.content_language) <= 100
            )
        ):
            raise ValueError("content_language must be null or bounded nonempty text.")
        keywords = _as_tuple(self.keywords, field_name="keywords")
        if not all(isinstance(keyword, str) for keyword in keywords):
            raise ValueError("keywords must contain only text values.")
        if any(len(keyword) > MAX_IMPORT_KEYWORD_LENGTH for keyword in keywords):
            raise ValueError("A keyword exceeds its absolute safety ceiling.")
        if self.template_name is not None and not isinstance(self.template_name, str):
            raise ValueError("template_name must be text when provided.")
        if (
            self.template_name is not None
            and len(self.template_name) > MAX_IMPORT_TEMPLATE_NAME_LENGTH
        ):
            raise ValueError("template_name exceeds its absolute safety ceiling.")
        wikilinks = _as_tuple(self.wikilinks, field_name="wikilinks")
        if not all(
            isinstance(link, str) and link.strip() and len(link) <= MAX_IMPORT_TITLE_LENGTH
            for link in wikilinks
        ):
            raise ValueError("wikilinks must contain bounded non-blank text values.")
        dropped = _as_tuple(
            self.unimported_frontmatter_keys,
            field_name="unimported_frontmatter_keys",
        )
        if not all(
            isinstance(key, str) and key.strip() and len(key) <= MAX_IMPORT_KEYWORD_LENGTH
            for key in dropped
        ):
            raise ValueError(
                "unimported_frontmatter_keys must contain bounded non-blank text."
            )
        object.__setattr__(self, "keywords", keywords)
        object.__setattr__(self, "wikilinks", wikilinks)
        object.__setattr__(self, "unimported_frontmatter_keys", dropped)


@dataclass(frozen=True, slots=True)
class ImportSource:
    """A source reference with a relative display path and private execution path."""

    kind: ImportSourceKind
    display_path: str
    source_path: Path = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ImportSourceKind):
            raise TypeError("kind must be an ImportSourceKind.")
        if not isinstance(self.display_path, str):
            raise TypeError("display_path must be text.")
        if not self.display_path:
            raise ValueError("display_path must be a non-empty relative path.")
        if "\\" in self.display_path or "\x00" in self.display_path:
            raise ValueError("display_path must be a safe relative POSIX path.")
        display_path = PurePosixPath(self.display_path)
        if (
            display_path == PurePosixPath(".")
            or display_path.is_absolute()
            or ".." in display_path.parts
        ):
            raise ValueError("display_path must be a safe relative path.")
        if not isinstance(self.source_path, Path):
            raise TypeError("source_path must be a Path.")


@dataclass(frozen=True, slots=True)
class ProposedFolderMembership:
    """A proposed manual placement for one payload from a source item."""

    payload_index: int
    folder_segments: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.payload_index) is not int:
            raise TypeError("payload_index must be an integer.")
        if self.payload_index < 0:
            raise ValueError("payload_index must be a non-negative integer.")
        segments = _as_tuple(self.folder_segments, field_name="folder_segments")
        if not segments:
            raise ValueError("folder_segments must identify a folder.")
        for segment in segments:
            _validate_folder_segment(segment, field_name="folder_segments")
        object.__setattr__(self, "folder_segments", segments)


@dataclass(frozen=True, slots=True)
class ImportMatch:
    """Public reference to an existing note without private match fingerprints."""

    kind: ImportMatchKind
    note_id: str
    note_version: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, ImportMatchKind):
            raise TypeError("kind must be an ImportMatchKind.")
        if not isinstance(self.note_id, str) or not self.note_id:
            raise ValueError("note_id must be non-empty text.")
        if self.note_version is not None:
            if type(self.note_version) is not int:
                raise TypeError("note_version must be an integer.")
            if self.note_version < 0:
                raise ValueError("note_version must be a non-negative integer.")


@dataclass(frozen=True, slots=True)
class RootCollisionState:
    """Collision status and, when supplied, its explicit user resolution."""

    proposed_label: str
    collides: bool
    choice: RootCollisionChoice | None = None
    resolved_label: str | None = None

    def __post_init__(self) -> None:
        _validate_folder_segment(self.proposed_label, field_name="proposed_label")
        if not isinstance(self.collides, bool):
            raise TypeError("collides must be a boolean.")
        if not self.collides:
            if self.choice is not None or self.resolved_label is not None:
                raise ValueError("A non-colliding root cannot have a resolution.")
            return
        if self.choice is None:
            if self.resolved_label is not None:
                raise ValueError(
                    "An unresolved collision cannot have a resolved label."
                )
            return
        if not isinstance(self.choice, RootCollisionChoice):
            raise TypeError("choice must be a RootCollisionChoice.")
        if self.choice in {
            RootCollisionChoice.UNIQUE_SIBLING,
            RootCollisionChoice.RENAMED_ROOT,
        }:
            if self.resolved_label is None:
                raise ValueError("This collision choice requires a resolved label.")
            _validate_folder_segment(
                self.resolved_label,
                field_name="resolved_label",
            )
        elif self.resolved_label is not None:
            raise ValueError("Use-existing does not accept a different resolved label.")


@dataclass(frozen=True, slots=True)
class ImportBounds:
    """Finite resource and diagnostic limits for one planning operation."""

    max_files: int
    max_file_bytes: int
    max_total_bytes: int
    max_depth: int
    max_reason_length: int = 240
    max_entries: int = 10_000
    max_notes_per_file: int = 1_000
    max_keywords_per_note: int = 100

    def __post_init__(self) -> None:
        positive_fields = (
            "max_files",
            "max_file_bytes",
            "max_total_bytes",
            "max_reason_length",
            "max_entries",
            "max_notes_per_file",
            "max_keywords_per_note",
        )
        for field_name in positive_fields:
            value = getattr(self, field_name)
            if type(value) is not int:
                raise TypeError(f"{field_name} must be an integer.")
            if value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")
        absolute_ceilings = {
            "max_files": MAX_IMPORT_FILES,
            "max_file_bytes": MAX_IMPORT_FILE_BYTES,
            "max_total_bytes": MAX_IMPORT_TOTAL_BYTES,
            "max_entries": MAX_IMPORT_ENTRIES,
            "max_notes_per_file": MAX_IMPORT_NOTES_PER_FILE,
            "max_keywords_per_note": MAX_IMPORT_KEYWORDS_PER_NOTE,
        }
        for field_name, ceiling in absolute_ceilings.items():
            if getattr(self, field_name) > ceiling:
                raise ValueError(f"{field_name} exceeds its absolute safety ceiling.")
        if type(self.max_depth) is not int:
            raise TypeError("max_depth must be an integer.")
        if self.max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer.")
        if self.max_depth > MAX_IMPORT_DEPTH:
            raise ValueError("max_depth exceeds the absolute safety ceiling.")
        if self.max_file_bytes > self.max_total_bytes:
            raise ValueError("max_file_bytes cannot exceed max_total_bytes.")
        if self.max_reason_length > MAX_IMPORT_REASON_LENGTH:
            raise ValueError(
                "max_reason_length cannot exceed the absolute safety ceiling."
            )


_DEFAULT_ACTIONS = {
    ImportClassification.NEW: ImportAction.CREATE_NEW,
    ImportClassification.UNCHANGED_REPEAT: ImportAction.SKIP,
    ImportClassification.CHANGED_REPEAT: ImportAction.CREATE_NEW,
    ImportClassification.UNCERTAIN_MATCH: ImportAction.CREATE_NEW,
    ImportClassification.UNSUPPORTED: ImportAction.SKIP,
    ImportClassification.SKIPPED: ImportAction.SKIP,
    ImportClassification.EMPTY: ImportAction.SKIP,
    ImportClassification.FAILED: ImportAction.SKIP,
}


@dataclass(frozen=True, slots=True)
class ImportPreviewItem:
    """One immutable source-level preview with proposed note outcomes."""

    item_id: str
    source: ImportSource
    payloads: tuple[ParsedNotePayload, ...] = field(repr=False)
    memberships: tuple[ProposedFolderMembership, ...]
    classification: ImportClassification
    reason: str
    default_action: ImportAction
    selected_action: ImportAction
    allowed_actions: tuple[ImportAction, ...]
    match: ImportMatch | None
    replace_content: bool
    add_membership: bool

    def __post_init__(self) -> None:
        payloads = _as_tuple(self.payloads, field_name="payloads")
        memberships = _as_tuple(self.memberships, field_name="memberships")
        allowed_actions = _enum_tuple(
            self.allowed_actions,
            ImportAction,
            field_name="allowed_actions",
        )
        object.__setattr__(self, "payloads", payloads)
        object.__setattr__(self, "memberships", memberships)
        object.__setattr__(self, "allowed_actions", allowed_actions)

        _validate_import_item_id(self.item_id)
        if not isinstance(self.source, ImportSource):
            raise TypeError("source must be an ImportSource.")
        if self.match is not None and not isinstance(self.match, ImportMatch):
            raise TypeError("match must be an ImportMatch when provided.")
        if not all(isinstance(payload, ParsedNotePayload) for payload in payloads):
            raise ValueError("payloads must contain ParsedNotePayload values.")
        if not all(
            isinstance(membership, ProposedFolderMembership)
            for membership in memberships
        ):
            raise ValueError(
                "memberships must contain ProposedFolderMembership values."
            )
        if not isinstance(self.classification, ImportClassification):
            raise TypeError("classification must be an ImportClassification.")
        if not isinstance(self.reason, str):
            raise TypeError("reason must be text.")
        if (
            not self.reason.strip()
            or len(self.reason) > MAX_IMPORT_REASON_LENGTH
            or "\x00" in self.reason
        ):
            raise ValueError("reason must be bounded, safe text.")
        if not isinstance(self.default_action, ImportAction) or not isinstance(
            self.selected_action,
            ImportAction,
        ):
            raise TypeError("default and selected actions must be ImportAction values.")
        if not allowed_actions:
            raise ValueError("allowed_actions cannot be empty.")
        if len(set(allowed_actions)) != len(allowed_actions):
            raise ValueError("allowed_actions cannot contain duplicates.")
        if not isinstance(self.replace_content, bool) or not isinstance(
            self.add_membership,
            bool,
        ):
            raise TypeError("replace_content and add_membership must be booleans.")

        if self.selected_action is ImportAction.UPDATE_EXISTING and (
            self.match is None
            or self.match.kind
            not in {
                ImportMatchKind.EXACT,
                ImportMatchKind.USER_CONFIRMED,
            }
        ):
            raise ValueError("Update requires an exact or user-confirmed match.")

        self._validate_classification_contract(allowed_actions)

        if self.default_action not in allowed_actions:
            raise ValueError("default_action must be present in allowed_actions.")
        if self.selected_action not in allowed_actions:
            raise ValueError("selected_action must be present in allowed_actions.")
        if self.default_action is not _DEFAULT_ACTIONS[self.classification]:
            raise ValueError("default_action does not match the classification.")
        importable = self.classification not in NON_IMPORTABLE_CLASSIFICATIONS
        if importable and not payloads:
            raise ValueError("Importable items require at least one payload.")

        covered_payload_indexes: set[int] = set()
        for membership in memberships:
            if membership.payload_index >= len(payloads):
                raise ValueError("A membership payload index is outside payloads.")
            covered_payload_indexes.add(membership.payload_index)
        expected_payload_indexes = set(range(len(payloads)))

        if (
            self.replace_content
            and self.selected_action is not ImportAction.UPDATE_EXISTING
        ):
            raise ValueError("replace_content requires Update existing.")
        if self.selected_action is ImportAction.CREATE_NEW and not self.add_membership:
            raise ValueError("Create new requires membership approval.")
        if self.add_membership and covered_payload_indexes != expected_payload_indexes:
            raise ValueError("membership must cover every payload.")
        if ImportAction.UPDATE_EXISTING in allowed_actions and (
            len(payloads) != 1 or self.match is None or self.match.note_version is None
        ):
            raise ValueError(
                "Update authorization requires one payload and a current note version."
            )
        if self.selected_action is ImportAction.UPDATE_EXISTING and not (
            self.replace_content or self.add_membership
        ):
            raise ValueError("Update must replace content or add membership.")
        if self.selected_action is ImportAction.SKIP and (
            self.replace_content or self.add_membership
        ):
            raise ValueError("Skip cannot replace content or add membership.")

    def _validate_classification_contract(
        self,
        allowed_actions: tuple[ImportAction, ...],
    ) -> None:
        """Reject classification, match, and action combinations that cannot run."""
        if self.classification in NON_IMPORTABLE_CLASSIFICATIONS:
            if allowed_actions != (ImportAction.SKIP,):
                raise ValueError(
                    "Unsupported, skipped, empty and failed items must only allow Skip."
                )
            if self.match is not None:
                raise ValueError(
                    "Unsupported, skipped, empty and failed items cannot carry a match."
                )
            return

        if self.classification is ImportClassification.NEW:
            if self.match is not None:
                raise ValueError("New items cannot carry an existing-note match.")
            expected_actions = {ImportAction.SKIP, ImportAction.CREATE_NEW}
        elif self.classification in {
            ImportClassification.UNCHANGED_REPEAT,
            ImportClassification.CHANGED_REPEAT,
        }:
            if self.match is None or self.match.kind is not ImportMatchKind.EXACT:
                raise ValueError("Repeat classifications require an exact match.")
            expected_actions = {ImportAction.SKIP, ImportAction.CREATE_NEW}
            # A repeat of several records (task-32541: a two-row CSV imported
            # twice) has no single note to update -- "Update authorization
            # requires one payload" below would reject it -- so it offers Skip
            # and Create only. ``<= 1`` leaves an empty payload tuple to its
            # own, more specific rejection.
            if len(self.payloads) <= 1:
                expected_actions.add(ImportAction.UPDATE_EXISTING)
        else:
            if self.match is None or self.match.kind not in {
                ImportMatchKind.UNCERTAIN,
                ImportMatchKind.USER_CONFIRMED,
            }:
                raise ValueError(
                    "Uncertain classifications require an uncertain or user-confirmed match."
                )
            expected_actions = {ImportAction.SKIP, ImportAction.CREATE_NEW}
            if self.match.kind is ImportMatchKind.USER_CONFIRMED:
                expected_actions.add(ImportAction.UPDATE_EXISTING)

        if set(allowed_actions) != expected_actions:
            raise ValueError(
                "allowed_actions do not match the classification and match."
            )


@dataclass(frozen=True, slots=True)
class ImportItemDiagnostic:
    """Redacted, content-free diagnostic view of one preview item."""

    source_display_path: str
    classification: ImportClassification
    selected_action: ImportAction
    payload_count: int
    membership_count: int


@dataclass(frozen=True, slots=True)
class ImportPlanDiagnostic:
    """Immutable diagnostic projection safe for structured logging."""

    item_count: int
    proposed_folder_count: int
    items: tuple[ImportItemDiagnostic, ...]


@dataclass(frozen=True, slots=True)
class NoteImportPlan:
    """Aggregate immutable preview returned by the read-only planner."""

    bounds: ImportBounds
    items: tuple[ImportPreviewItem, ...]
    proposed_folder_paths: tuple[tuple[str, ...], ...]
    root_collision: RootCollisionState | None = None

    def __post_init__(self) -> None:
        items = _as_tuple(self.items, field_name="items")
        raw_paths = _as_tuple(
            self.proposed_folder_paths,
            field_name="proposed_folder_paths",
        )
        paths: list[tuple[str, ...]] = []
        for raw_path in raw_paths:
            segments = _as_tuple(raw_path, field_name="proposed_folder_paths")
            if not segments:
                raise ValueError("A proposed folder path cannot be empty.")
            for segment in segments:
                _validate_folder_segment(
                    segment,
                    field_name="proposed_folder_paths",
                )
            paths.append(segments)

        if not isinstance(self.bounds, ImportBounds):
            raise TypeError("bounds must be ImportBounds.")
        if not all(isinstance(item, ImportPreviewItem) for item in items):
            raise ValueError("items must contain ImportPreviewItem values.")
        if len({item.item_id for item in items}) != len(items):
            raise ValueError("Preview item identifiers must be unique.")
        selected_update_targets = tuple(
            item.match.note_id
            for item in items
            if item.selected_action is ImportAction.UPDATE_EXISTING
            and item.match is not None
        )
        if len(set(selected_update_targets)) != len(selected_update_targets):
            raise ValueError("The plan contains a duplicate update target.")
        if len(set(paths)) != len(paths):
            raise ValueError("Proposed folder paths cannot contain duplicates.")
        if any(len(item.reason) > self.bounds.max_reason_length for item in items):
            raise ValueError("An item reason exceeds bounds.max_reason_length.")
        if self.root_collision is not None and not isinstance(
            self.root_collision,
            RootCollisionState,
        ):
            raise ValueError("root_collision must be RootCollisionState when provided.")

        object.__setattr__(self, "items", items)
        object.__setattr__(self, "proposed_folder_paths", tuple(paths))

    def to_diagnostic(self) -> ImportPlanDiagnostic:
        """Return the only supported content-free serialization for logging."""
        diagnostic_items = tuple(
            ImportItemDiagnostic(
                source_display_path=item.source.display_path,
                classification=item.classification,
                selected_action=item.selected_action,
                payload_count=len(item.payloads),
                membership_count=len(item.memberships),
            )
            for item in self.items
        )
        return ImportPlanDiagnostic(
            item_count=len(self.items),
            proposed_folder_count=len(self.proposed_folder_paths),
            items=diagnostic_items,
        )


def creatable_wikilink_keys(plan: NoteImportPlan) -> dict[str, str]:
    """Map every link key this plan can resolve to the item that will own it.

    Each single-note source the plan creates is addressable the two ways
    Obsidian addresses it: by its vault-relative path without the extension and
    by its bare file name. A name two sources share resolves to neither, so an
    ambiguous link stays literal rather than pointing at a guess.

    Args:
        plan: The reviewed plan whose selected actions decide what exists.

    Returns:
        Comparable link keys mapped to the ``item_id`` that will create them.
    """
    item_ids: dict[str, str] = {}
    ambiguous: set[str] = set()
    for item in plan.items:
        if item.selected_action is not ImportAction.CREATE_NEW or len(
            item.payloads
        ) != 1:
            continue
        parts = PurePosixPath(item.source.display_path).parts
        if item.source.kind is ImportSourceKind.DIRECTORY_MEMBER:
            parts = parts[1:]
        if not parts:
            continue
        path = PurePosixPath(*parts)
        for target in (path.with_suffix("").as_posix(), path.stem):
            key = wikilink_key(target)
            if not key or key in ambiguous:
                continue
            if item_ids.setdefault(key, item.item_id) != item.item_id:
                ambiguous.add(key)
                del item_ids[key]
    return item_ids


def planned_change_count(action: ImportAction, payload_count: int) -> int:
    """Return how many separate changes one reviewed source settles.

    A source that creates notes settles one change per note; every other
    action settles exactly one. This is the receipt ledger's own unit, and it
    is defined once (task-32258) because the review counts SOURCES and the
    two numbers were being read as one -- "Review 66 items" over a progress
    line that said "67 of 67".

    Args:
        action: The action the review settled on for the source.
        payload_count: How many notes the source parsed into.

    Returns:
        The number of durable outcome rows the source is worth.
    """
    return payload_count if action is ImportAction.CREATE_NEW else 1


def item_embedded_file_count(item: ImportPreviewItem) -> int:
    """Count the embeds this one reviewed source will leave as text.

    Only the payloads whose body this item actually WRITES are counted: a
    create writes every payload, an update writes them only when it is
    replacing the stored content, and a skip writes nothing (task-32618).

    Args:
        item: One reviewed preview item.

    Returns:
        How many ``![[…]]`` embeds the resulting note(s) will show as text.
    """
    if item.selected_action is ImportAction.CREATE_NEW or (
        item.selected_action is ImportAction.UPDATE_EXISTING and item.replace_content
    ):
        return sum(embedded_file_count(payload.content) for payload in item.payloads)
    return 0


def embedded_file_plan_count(plan: NoteImportPlan) -> int:
    """Count every embed this plan will leave as text, across its items."""
    return sum(item_embedded_file_count(item) for item in plan.items)


def planned_plan_change_count(plan: NoteImportPlan) -> int:
    """Return the planned-change total for one reviewed plan."""
    return sum(
        planned_change_count(item.selected_action, len(item.payloads))
        for item in plan.items
    )


def resolved_wikilink_count(plan: NoteImportPlan) -> int:
    """Count the `[[links]]` this plan will rewrite as note links.

    A link to a note outside the batch, an attachment or a heading is left as
    the author wrote it, so it is not counted (task-32178).

    Args:
        plan: The reviewed plan the receipt is about to report on.

    Returns:
        How many recorded links resolve to a note the same plan creates.
    """
    keys = creatable_wikilink_keys(plan)
    if not keys:
        return 0
    return sum(
        wikilink_key(link) in keys
        for item in plan.items
        if item.selected_action is ImportAction.CREATE_NEW
        for payload in item.payloads
        for link in payload.wikilinks
    )
