"""Pure display-state contract for the Library media viewer canvas."""

from __future__ import annotations

import io
import itertools
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence
from urllib.parse import unquote

from tldw_chatbook.Workspaces.conversation_browser_state import (
    format_console_relative_age,
)
from tldw_chatbook.Library.library_media_state import _trailing_regional_indicators

_ID_KEYS = ("id", "media_id", "uuid")
_TYPE_KEYS = ("type", "media_type")
# task-32234 (critique #9 row 3): there is no media-type allowlist any more.
# It named plaintext/markdown/obsidian_note/video/audio and ran BEFORE the
# content sniff, which is backwards -- local_file_ingestion.py maps .md,
# .txt, .rst, .csv and .log all onto the single "plaintext" type, so the
# type never proved anything about the content either way, and every type it
# left out (document, article, pdf…) had its real Markdown painted
# literally. ``looks_like_markdown_content`` is now the whole rule; see
# ``_is_markdown_media``.
_ATX_HEADING_RE = re.compile(r"^#{1,6}\s+\S")
_TABLE_SEPARATOR_ROW_RE = re.compile(r"^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$")

# task-2858 review fix: ``looks_like_markdown_content`` runs on the UI thread
# inside ``build_library_media_viewer_state`` every time LibraryScreen opens
# an item with ``include_content=True`` -- an unbounded ``splitlines()`` scan
# over a large transcript/document costs a full line-list allocation plus a
# full-content regex sweep just to pick a *default* view. These caps bound
# that cost to a small, constant-size prefix of the content. Semantics: this
# only changes the DEFAULT view -- a document whose first markdown marker
# sits beyond the sniff window will now default to Raw instead of Rendered,
# but the Raw/Rendered toggle remains available, so the content is never
# hidden or altered, only the initial view choice is heuristic. Acceptable
# by design.
MAX_MARKDOWN_SNIFF_CHARS = 32_000
MAX_MARKDOWN_SNIFF_LINES = 200
# Match the media list's temporal field + label (library_media_state._UPDATED_KEYS)
# so the same item reads the same "Updated: <age>" in the list and the viewer.
_UPDATED_KEYS = ("last_modified", "ingestion_date", "date", "updated_at")

#: task-32068: the placeholder audio/video/PDF/ebook ingestion stores when a
#: file names no author. Case-folded before comparing.
_PLACEHOLDER_AUTHOR = "unknown"

_EMPTY_EDIT_FIELDS: dict[str, str] = {
    "title": "",
    "author": "",
    "url": "",
    "keywords": "",
}

#: TASK-34000.32 (L-22): keys the Reader's detail loader attaches to a local
#: detail whose ``file://`` source names a regular file that exists on this
#: host -- the path to reveal, and the host's label for doing so. Set only
#: by ``LibraryMediaController._annotate_library_media_original_file``.
MEDIA_ORIGINAL_REVEAL_PATH_KEY = "_library_original_reveal_path"
MEDIA_ORIGINAL_REVEAL_LABEL_KEY = "_library_original_reveal_label"
#: TASK-34000.32 fix round 1 (m-9): the only labels a reveal action carries
#: (``Utils/file_manager_reveal.file_manager_reveal_label``'s outputs). The
#: label becomes a Button label, which parses markup.
MEDIA_ORIGINAL_REVEAL_LABELS = frozenset({"Show in Finder", "Show in folder"})
_WINDOWS_DRIVE_URL_PATH_RE = re.compile(r"^/[A-Za-z]:[/\\]")
#: Fix round 1 (I-1): on Windows a candidate must be drive-absolute. A UNC
#: (``\\host\share``) or device (``\\?\``, ``\\.\``) path is refused
#: before any filesystem call: a ``stat`` of one opens an SMB session to the
#: named host and sends the user's NTLM hash, and a shared chatbook can plant
#: such a ``url`` (its manifest is imported verbatim).
_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[A-Za-z]:[/\\]")


@dataclass(frozen=True)
class LibraryMediaHighlightRow:
    """One reading highlight row in the Library media viewer's highlights section.

    Attributes:
        highlight_id: Stable id of the highlight, as returned by
            ``media_reading_scope_service.list_highlights``/``create_highlight``.
        quote: The highlighted quote text.
        note: Optional note attached to the highlight, or "" when absent.
        color: Optional highlight color, or "" when absent.
        display_text: Ready-to-render text for the row (quote, plus a
            "Color: .../Note: ..." line when either is present).
    """

    highlight_id: str
    quote: str
    note: str
    color: str
    display_text: str


@dataclass(frozen=True)
class LibraryMediaViewerState:
    """Pure display state for the Library media viewer canvas.

    Attributes:
        media_id: Stable id of the viewed media item, or "" when empty.
        title: Media title, or "" when absent.
        metadata_lines: Ordered, ready-to-render metadata lines (Type is
            always present; Author/URL/Keywords/Updated appear only when
            their source data is present).
        content: Full content/transcript text, or "" when none.
        analysis: Analysis content text, or "" when none.
        has_content: Whether ``content`` is non-blank.
        has_analysis: Whether ``analysis`` is non-blank.
        version: Optimistic-locking version from the detail row, or None.
        edit_fields: Current values for the edit form, keyed by
            "title"/"author"/"url"/"keywords".
        read_later: Whether the item is currently saved for read-it-later,
            sourced from the detail's ``is_read_it_later`` flag (as set by
            ``LocalMediaReadingService._enrich_with_read_it_later_state``).
        media_type: The raw type string (``type``/``media_type`` on the
            detail), or "unknown" when absent -- the same value shown on
            the "Type: ..." metadata line.
        is_markdown: Whether the Content section should default to the
            Rendered (Markdown) view rather than Raw -- true when
            ``content`` actually contains markdown syntax, whatever the
            item's type (task-32234; see ``looks_like_markdown_content``).
        can_rename_speakers: TASK-31745 -- whether this item is a finished
            meeting recording whose speakers can still be renamed (its
            meeting folder survives; see ``can_rename_meeting_speakers``).
            The screen resolves it; the reader only renders it.
        speaker_legend_rows: ``(cluster_id, display_label)`` for every
            speaker in that meeting, in first-seen transcript order, or ()
            for anything else.
        original_action: TASK-34000.32 (L-22) -- what the More strip's
            original-source action does: "open" (an http(s) source),
            "reveal" (a local original the loader found on this host), or
            "" (no button). See ``media_original_action``.
        original_target: The URL to open or the path to reveal, or "".
        original_label: The action's label ("Open original", or the host's
            reveal wording), or "".
    """

    media_id: str
    title: str
    metadata_lines: tuple[str, ...]
    content: str
    analysis: str
    has_content: bool
    has_analysis: bool
    version: int | None
    edit_fields: dict[str, str]
    read_later: bool
    media_type: str
    is_markdown: bool
    backend: str
    canonical_id: str
    original_source: str
    stored_representation: str
    can_rename_speakers: bool = False
    speaker_legend_rows: tuple[tuple[str, str], ...] = ()
    # TASK-34000.32 (L-22): what the More strip's original-source action
    # does -- see ``media_original_action``. "" composes no button.
    original_action: str = ""
    original_target: str = ""
    original_label: str = ""


def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def media_original_file_candidates(url: str) -> tuple[str, ...]:
    """Absolute local paths a ``file://`` source may name -- pure, no I/O.

    TASK-34000.32 (L-22). Local imports store ``f"file://{path.absolute()}"``
    without percent-encoding, so the text after the scheme is tried as
    written first, then percent-decoded for a URL another tool encoded.
    ``file://localhost/...`` names the same file as ``file:///...``, and
    ``file:///C:/...`` drops its leading slash on Windows. Anything else --
    ``http(s)``, the synthetic ``local://`` URL, a relative or NUL-bearing
    path, and on Windows any path that is not drive-absolute (a UNC share or
    a device: fix round 1, I-1) -- names no local file.

    Args:
        url: The detail's stored ``url``.

    Returns:
        The distinct absolute candidates, in preference order.
    """
    text = str(url or "").strip()
    if text[:7].lower() != "file://":
        return ()
    rest = text[7:]
    if rest[:10].lower() == "localhost/":
        rest = rest[9:]
    windows = sys.platform == "win32"
    candidates: list[str] = []
    for candidate in (rest, unquote(rest)):
        if windows and _WINDOWS_DRIVE_URL_PATH_RE.match(candidate):
            candidate = candidate[1:]
        absolute = (
            _WINDOWS_DRIVE_PATH_RE.match(candidate) is not None
            if windows
            else candidate.startswith("/")
        )
        if absolute and "\x00" not in candidate and candidate not in candidates:
            candidates.append(candidate)
    return tuple(candidates)


def media_original_action(detail: Mapping[str, Any]) -> tuple[str, str, str]:
    """What the Reader's original-source action does (TASK-34000.32 L-22).

    Args:
        detail: A detail mapping, possibly carrying the loader's reveal keys.

    Returns:
        ``("open", url, "Open original")`` for an http(s) source;
        ``("reveal", path, label)`` when the loader attached a present file
        and this host can reveal it; ``("", "", "")`` otherwise.
    """
    url = _text(detail.get("url"))
    if url.lower().startswith(("http://", "https://")):
        return ("open", url, "Open original")
    path = _text(detail.get(MEDIA_ORIGINAL_REVEAL_PATH_KEY))
    label = _text(detail.get(MEDIA_ORIGINAL_REVEAL_LABEL_KEY))
    if path and label in MEDIA_ORIGINAL_REVEAL_LABELS:
        return ("reveal", path, label)
    return ("", "", "")


def media_original_url_refusal(url: str) -> str:
    """Why an http(s) original must not go to a browser, or "" (fix round 1).

    m-4: a control character (C0, DEL or C1) would reach the browser
    launcher -- osascript, which writes to the TUI's terminal, on macOS;
    xdg-open's argv on Linux. Such an address is refused, not stripped:
    stripping would open a different address than the one stored.

    Args:
        url: The address ``media_original_action`` would open.

    Returns:
        The toast that says why it was not opened, or "".
    """
    if any(ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F for char in url):
        return "This item's web address has control characters, so it wasn't opened."
    if "\\" in url:
        return "This item's web address has an unsupported backslash, so it wasn't opened."
    return ""


def _first_present_text(detail: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = detail.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def _keywords_text(detail: Mapping[str, Any]) -> str:
    keywords = detail.get("keywords")
    if keywords is None:
        return ""
    if isinstance(keywords, str):
        return keywords.strip()
    if isinstance(keywords, Sequence):
        items = [str(item).strip() for item in keywords if str(item).strip()]
        return ", ".join(items)
    return ""


def _display_keywords_text(keywords_text: str) -> str:
    """The Info 'Keywords:' line, with any dangling half-flag dropped (task-32087).

    A regional-indicator flag is a PAIR of code points painted as one 2-cell
    glyph; a LONE trailing indicator is measured as one cell by rich/Textual
    but painted as a 2-cell box by a terminal, so the Reader Info frame drifts
    +2 (critique #8: the "Keywords:" line the list-row suffix guard task-32044
    never reached). Reuse that guard's ``_trailing_regional_indicators`` per
    comma-separated keyword so only WHOLE flags -- which rich and the terminal
    both measure as 2 cells -- ever paint here; the measured width is then the
    painted width and the frame stays aligned. Display only: the RAW
    ``_keywords_text`` still feeds the edit form so a save round-trips the
    stored keyword verbatim. (Not covered: Textual's own ``Content.wrap`` can
    still split a whole pair mid-grapheme when a single keyword is wider than
    the pane -- a framework segmentation limit, not a value this seam owns.)
    """
    parts: list[str] = []
    for part in keywords_text.split(", "):
        if _trailing_regional_indicators(part) % 2:
            part = part[:-1]
        if part:
            parts.append(part)
    return ", ".join(parts)


def _version(detail: Mapping[str, Any]) -> int | None:
    value = detail.get("version")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def looks_like_markdown_content(content: str) -> bool:
    """Return True when ``content`` contains at least one line of real markdown syntax.

    Since task-32234 this is the WHOLE "default to Rendered" rule, for
    every media type -- the stored type never proved anything about the
    content (ingestion maps .md, .txt, .csv and .log all onto
    ``"plaintext"``), so only the text itself is evidence. Recognised: an
    ATX heading (``# ...`` through ``###### ...``), a fenced code block, or
    a GFM table separator row (e.g. ``| --- | --- |``). A bare ``---``
    thematic break does not count on its own -- only a separator row that
    also has at least one ``|`` reads as an actual table.

    The scan is bounded to the first ``MAX_MARKDOWN_SNIFF_CHARS`` characters
    and ``MAX_MARKDOWN_SNIFF_LINES`` lines of ``content`` (see that
    constant's comment) -- this is a "pick a default view" heuristic, not
    an exhaustive search, so a marker that only appears past the sniff
    window is not found and the item defaults to Raw instead of Rendered.

    Args:
        content: The media item's stored content/transcript text.

    Returns:
        True when ``content`` looks like markdown within the bounded
        sniff window, else False.
    """
    if not content:
        return False
    sniff = content[:MAX_MARKDOWN_SNIFF_CHARS]
    lines = itertools.islice(io.StringIO(sniff, newline=None), MAX_MARKDOWN_SNIFF_LINES)
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if _ATX_HEADING_RE.match(stripped):
            return True
        if stripped.startswith("```"):
            return True
        if _TABLE_SEPARATOR_ROW_RE.match(stripped):
            return True
    return False


def _is_markdown_media(media_type: str, content: str) -> bool:
    """Whether the Reader defaults to the rendered view for this item.

    task-32234 (critique #9 row 3): the media-type allowlist used to run
    BEFORE the content sniff, so a `document` whose text starts `# Roadmap
    sync` painted its hashes literally while Info said "No Markdown
    formatting to render" -- a sentence the user could disprove by looking
    at the screen. The content is the only honest evidence, and the sniff
    is already bounded (MAX_MARKDOWN_SNIFF_CHARS/LINES), so it now decides
    alone for every type. `media_type` is kept in the signature: the
    "Type: markdown (stored as plaintext)" line in the caller still needs it.

    Args:
        media_type: The item's stored media type. Unused by the decision,
            kept for the caller's own type-aware copy.
        content: The item's stored content/transcript text.

    Returns:
        True when the Reader should open on the rendered view.
    """
    return looks_like_markdown_content(content)


def _empty_state() -> LibraryMediaViewerState:
    return LibraryMediaViewerState(
        media_id="",
        title="",
        metadata_lines=(),
        content="",
        analysis="",
        has_content=False,
        has_analysis=False,
        version=None,
        edit_fields=dict(_EMPTY_EDIT_FIELDS),
        read_later=False,
        media_type="",
        is_markdown=False,
        backend="local",
        canonical_id="",
        original_source="",
        stored_representation="No stored content",
    )


def _latest_version_analysis_text(detail: Mapping[str, Any]) -> str:
    """Return the newest document version's analysis text, or "".

    Local media detail rows never carry ``analysis_content`` at the top
    level -- it lives on ``DocumentVersions`` rows only (see
    ``Client_Media_DB_v2.create_document_version``). ``get_media_item``'s
    ``versions`` list is already ordered newest-first
    (``get_all_document_versions`` sorts ``ORDER BY version_number DESC``),
    so the first entry's ``analysis_content`` is the current analysis --
    including intentionally blank when the latest version cleared it.

    Args:
        detail: A ``get_media_item`` detail mapping, possibly carrying a
            ``versions`` list.

    Returns:
        The latest version's stripped analysis text, or "" when there are
        no versions or the newest one has none.
    """
    versions = detail.get("versions")
    if not isinstance(versions, Sequence) or isinstance(versions, (str, bytes)):
        return ""
    for version in versions:
        if isinstance(version, Mapping):
            return _text(version.get("analysis_content"))
    return ""


def build_library_media_viewer_state(
    detail: Mapping[str, Any] | None,
    *,
    now: datetime | None = None,
    arrival_note: str = "",
    backend: str = "local",
    canonical_id: str = "",
) -> LibraryMediaViewerState:
    """Build the Library media viewer canvas display state.

    Args:
        detail: A ``get_media_item`` detail mapping (the Media row plus a
            ``keywords`` list and ``content``), or None/non-mapping when no
            media item is loaded yet. Tolerated to have missing/None fields.
        now: Reference time for the "Updated" relative-age label; defaults
            to the current UTC time.
        arrival_note: One-shot context line rendered FIRST in the metadata
            lines (task-2223: e.g. reaching this item via a dedup-matched
            ingest row); empty renders nothing extra.
        backend: Provenance backend displayed by Reader Info.
        canonical_id: Stable backend-qualified id. When omitted, it is
            derived from ``backend`` and the detail's media id.

    Returns:
        Immutable viewer state: title, ordered metadata lines, content,
        analysis, presence flags, version, and edit-form field values.
    """
    if not isinstance(detail, Mapping):
        return _empty_state()

    reference_now = now if now is not None else datetime.now(timezone.utc)

    media_id = _first_present_text(detail, _ID_KEYS)
    title = _text(detail.get("title"))
    media_type = _first_present_text(detail, _TYPE_KEYS) or "unknown"
    author = _text(detail.get("author"))
    url = _text(detail.get("url"))
    keywords_text = _keywords_text(detail)
    updated_raw = _first_present_text(detail, _UPDATED_KEYS)
    updated_age = (
        format_console_relative_age(updated_raw, now=reference_now)
        if updated_raw
        else ""
    )

    content = _text(detail.get("content"))
    is_markdown = _is_markdown_media(media_type, content)

    lines: list[str] = []
    # (task-2223) One-shot arrival context, e.g. reaching this item via a
    # dedup-matched ingest row -- rendered first so the "why am I here"
    # is answered before the metadata.
    if arrival_note:
        lines.append(arrival_note)
    # task-4023 AC#7: an item the viewer renders as Markdown must not
    # introduce itself as "Type: plaintext" -- say what the user is
    # looking at, while still naming the stored type honestly.
    if is_markdown and media_type == "plaintext":
        lines.append("Type: markdown (stored as plaintext)")
    else:
        lines.append(f"Type: {media_type}")
    if author and author.strip().casefold() != _PLACEHOLDER_AUTHOR:
        # task-32068: "Unknown" is what most local ingest paths write when
        # they find no author (audio/video/PDF/ebook all do), so a stored
        # "Unknown" is the ABSENCE of an author, not one. Dropping the line
        # here drops the Reader's byline with it -- the byline reads these
        # lines -- without touching ``edit_fields``, which still prefills
        # what is genuinely stored.
        lines.append(f"Author: {author}")
    if url and not url.startswith("local://"):
        # The synthetic "local://media/{id}" placeholder (and any other
        # local:// scheme value) is an internal identifier, not a
        # user-meaningful link -- hide it from the metadata lines while
        # still prefilling it in the edit form's URL field (L3).
        lines.append(f"URL: {url}")
    keywords_display = _display_keywords_text(keywords_text)
    if keywords_display:
        lines.append(f"Keywords: {keywords_display}")
    if updated_age:
        lines.append(f"Updated: {updated_age}")

    analysis = _text(detail.get("analysis_content")) or _latest_version_analysis_text(
        detail
    )
    read_later = bool(detail.get("is_read_it_later"))
    original_action, original_target, original_label = media_original_action(detail)

    return LibraryMediaViewerState(
        media_id=media_id,
        title=title,
        metadata_lines=tuple(lines),
        content=content,
        analysis=analysis,
        has_content=bool(content),
        has_analysis=bool(analysis),
        version=_version(detail),
        edit_fields={
            "title": title,
            "author": author,
            "url": url,
            "keywords": keywords_text,
        },
        read_later=read_later,
        media_type=media_type,
        is_markdown=is_markdown,
        backend=backend,
        canonical_id=canonical_id
        or (f"{backend}:media:{media_id.removeprefix('media-')}" if media_id else ""),
        original_source=url,
        stored_representation=(
            "Complete stored text" if content else "No stored content"
        ),
        original_action=original_action,
        original_target=original_target,
        original_label=original_label,
    )


def find_content_matches(content: str | None, query: str | None) -> tuple[int, ...]:
    """Find the 0-based line indices of lines containing ``query`` in ``content``.

    Matching is case-insensitive and a line is reported at most once even
    when the query occurs multiple times on it. This is the pure core of
    the Library media viewer's in-content search -- the widget/screen layer
    is responsible for scrolling to (and optionally highlighting) the
    resulting line indices.

    The query is stripped before matching so a padded query (e.g. a
    trailing space from the search box) counts and scrolls to the same
    lines the viewer highlights -- the highlighter strips too, so both
    stay in lockstep regardless of what the caller passes.

    Args:
        content: Full content/transcript text to search within. Tolerated
            to be None/blank, which yields no matches.
        query: Search text to look for. Tolerated to be None/blank (or
            whitespace-only), which yields no matches.

    Returns:
        Ordered (ascending) line indices of matching lines, or an empty
        tuple when either ``content`` or the stripped ``query`` is blank,
        or there are no matches.
    """
    if not content or not query:
        return ()
    needle = query.strip().lower()
    if not needle:
        return ()
    return tuple(
        index
        for index, line in enumerate(content.split("\n"))
        if needle in line.lower()
    )


def _highlight_id_text(highlight: Mapping[str, Any]) -> str:
    value = highlight.get("id")
    if value is None:
        return ""
    return str(value)


def build_library_media_highlight_rows(
    highlights: Sequence[Mapping[str, Any]] | None,
) -> tuple[LibraryMediaHighlightRow, ...]:
    """Build the Library media viewer's highlight rows from raw highlight dicts.

    Args:
        highlights: Highlight mappings as returned by
            ``media_reading_scope_service.list_highlights`` (each with at
            least ``id``/``quote``, optionally ``note``/``color``). Tolerated
            to be None, or to contain non-mapping/blank-quote entries, which
            are skipped.

    Returns:
        Immutable, ready-to-render highlight rows in the given order.
    """
    rows: list[LibraryMediaHighlightRow] = []
    for highlight in highlights or ():
        if not isinstance(highlight, Mapping):
            continue
        quote = _text(highlight.get("quote"))
        if not quote:
            continue
        note = _text(highlight.get("note"))
        color = _text(highlight.get("color"))
        lines = [f"“{quote}”"]
        extras = []
        if color:
            extras.append(f"Color: {color}")
        if note:
            extras.append(f"Note: {note}")
        if extras:
            lines.append(" · ".join(extras))
        rows.append(
            LibraryMediaHighlightRow(
                highlight_id=_highlight_id_text(highlight),
                quote=quote,
                note=note,
                color=color,
                display_text="\n".join(lines),
            )
        )
    return tuple(rows)


#: The Edit metadata form's four fields, in form order -- the keys of
#: ``LibraryMediaViewerState.edit_fields`` and of the screen's draft.
MEDIA_EDIT_FORM_FIELDS: tuple[str, ...] = ("title", "author", "url", "keywords")


def media_edit_form_dirty(
    draft: Mapping[str, str] | None, baseline: Mapping[str, str]
) -> bool:
    """Whether the Edit metadata form's typed values differ from the saved ones.

    TASK-34000.22 (ADR-055 Pattern D): the ONE predicate every exit from the
    form reads -- Escape, Back, another row, a rail row, the nav bar and
    Ctrl+Q -- so the footer chip, the veto toast, the "Discard changes"
    label and the refusal itself can never disagree. Raw string compare, no
    stripping (ADR-293: persistence never strips, so a trailing space the
    user typed is a change the exit must not drop).

    Args:
        draft: The typed values keyed by ``MEDIA_EDIT_FORM_FIELDS``, or
            None while no draft stands (the form is closed, or was reset
            for another item).
        baseline: The saved values (``LibraryMediaViewerState.edit_fields``).

    Returns:
        True when any of the four fields differs. None is clean, and so is
        a draft equal to the baseline (opened and untouched, or typed and
        then put back).
    """
    if draft is None:
        return False
    return any(
        str(draft.get(key, "") or "") != str(baseline.get(key, "") or "")
        for key in MEDIA_EDIT_FORM_FIELDS
    )


def media_analysis_dirty(draft: str | None, baseline: str) -> bool:
    """Whether the analysis form's typed text differs from the saved analysis.

    The analysis twin of ``media_edit_form_dirty`` (TASK-34000.22): raw
    compare, None is clean, a draft typed back to the baseline is clean
    again.

    Args:
        draft: The TextArea's text as last reported, or None while no draft
            stands.
        baseline: The analysis the Reader displays
            (``LibraryMediaViewerState.analysis``; "" when there is none).

    Returns:
        True when the two differ.
    """
    if draft is None:
        return False
    return draft != baseline


def detail_analysis_text(detail: Mapping[str, Any]) -> str:
    """Public read of the analysis the Reader would DISPLAY for ``detail``.

    Qodo on #2602: this returned only the newest version's text, while
    ``build_library_media_viewer_state`` prefers a top-level
    ``analysis_content`` and falls back to versions -- so a detail carrying
    the top-level form with no versions displayed an analysis while both
    callers here reported none (Find refused it, and the bulk Analyze gate
    counted the item as un-analyzed). Both want "the analysis the Reader
    shows", and ``_library_media_unanalyzed_ids`` says exactly that in its
    own docstring, so the precedence is fixed once, here.

    Args:
        detail: A ``get_media_item`` detail mapping.

    Returns:
        The displayed analysis text, or "" when there is none.
    """
    return _text(detail.get("analysis_content")) or _latest_version_analysis_text(
        detail
    )


def analysis_find_unavailable_reason(
    *, mode: str, analysis: str, generating: bool, editing: bool, external: bool = False
) -> str:
    """Why Find cannot open on the Reader tab being read, or "" when it can.

    Qodo on #2378: Find opens the bar for the tab being read, and the
    Analysis tab composes its bar only around analysis text. With no text
    (or while generating / editing) there is nothing to mount, so the
    gesture must be disabled with a reason instead of silently arming
    ``find_open``. The Read tab always has a body to search.

    Args:
        mode: The Reader mode (``"read"``, ``"analysis"``, ...).
        analysis: The current analysis text, or "".
        generating: Whether an analysis is being generated.
        editing: Whether the analysis edit form is open.
        external: Whether this is a server ("external") detail. Those
            compose the READ body whatever mode was retained
            (``_compose_active_body``'s first branch is
            ``external_detail or reader_mode == "read"``), so they always
            have a bar to mount and are always searchable.

    Returns:
        The user-facing reason, or "" when Find is available.
    """
    # task-32348 (critique #10, B D4): Find mounts the bar that
    # ``_compose_active_body`` composes, and only the Read and Analysis
    # bodies compose one. On Info/Highlights the gate returned "" (the
    # function only ever considered the Analysis tab), so the button was
    # enabled, armed ``find_open``, mounted nothing, and left focus outside
    # any Input -- where the next typed character fired the screen's own
    # accelerators ("t" armed "Delete this media?", B D4a).
    if external:
        # Qodo on #2602: an external detail renders the Read body no matter
        # which mode the session carried in, so refusing it on a retained
        # "info"/"highlights" would disable Find over text that is on screen
        # -- and the gate returned "" for every non-analysis mode before this
        # task, so that would be a regression, not a tightening.
        return ""
    if mode in ("info", "highlights"):
        return "This tab has no text to search · switch to Read or Analysis."
    if mode != "analysis":
        return ""
    if generating:
        return "Analysis is still generating."
    if editing:
        return "Finish editing the analysis first."
    if not analysis.strip():
        return "No analysis to search yet."
    return ""
