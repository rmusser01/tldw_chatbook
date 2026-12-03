"""Choose an imported document's title and author (TASK-34000.33, L-20).

With Title left blank, every import used to be filed under its file name:
the stem was filled in before any processor ran, so a PDF's own Title and
Author metadata, a page's ``<title>`` and a Markdown file's first heading
never got a say. A title or author the user types still always wins; then
the document's own; the file name only when it has none.

Stdlib-only at import (PyYAML loads inside the front-matter read).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from typing import Any

#: Markdown files keep the ``plaintext`` type; these suffixes get a title read.
MARKDOWN_SUFFIXES: frozenset[str] = frozenset({".md", ".markdown"})
UNKNOWN_AUTHOR = "Unknown"
#: What document tools write when they have no real title or author.
_PLACEHOLDERS = frozenset({"untitled", "untitled document", "unknown", "anonymous"})
#: "Microsoft Word - draft.docx", "paper.pdf": a file name, not a title.
#: Behind Word's own prefix a name may hold spaces ("Microsoft Word - Q3
#: report v2.docx"); without it, a space means a title ("Converting .md to
#: .html").
_FILE_NAME_TITLE = re.compile(
    r"(?:microsoft (?:word|powerpoint|excel) - [^/\\]+|[^\s/\\]+)"
    r"\.(?:pdf|docx?|odt|rtf|txt|md|pptx?|xlsx?|html?|epub)",
    re.IGNORECASE,
)
#: A fence run and what follows it on the line (an opener's info string).
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_ATX_H1 = re.compile(r"^ {0,3}#[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_SETEXT_H1_UNDERLINE = re.compile(r"^ {0,3}=+[ \t]*$")
#: A front-matter block longer than this is not front matter.
_FRONT_MATTER_MAX_LINES = 200
#: A UTF-8 byte-order mark some editors put before the front matter.
_BOM = chr(0xFEFF)


def entered(value: object) -> str | None:
    """What the user typed, trimmed; ``None`` when blank or not text."""
    if not isinstance(value, str):
        return None
    return value.strip() or None


def meaningful(value: object, *, reject: Collection[str] = ()) -> str | None:
    """A document-supplied title or author worth using, whitespace-collapsed.

    Args:
        value: The candidate.
        reject: Values that are not titles for this source (its file name).

    Returns:
        The cleaned text, or ``None`` for non-text, blank, a placeholder
        ("Untitled", "Unknown"), a bare file name ("draft.docx",
        "Microsoft Word - draft.docx") or a value in ``reject``.
    """
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if (
        not text
        or text in reject
        or text.casefold() in _PLACEHOLDERS
        or _FILE_NAME_TITLE.fullmatch(text)
    ):
        return None
    return text


def resolve_title_and_author(
    result: Mapping[str, Any],
    *,
    user_title: str | None,
    user_author: str | None,
    fallback_title: str,
    reject_titles: Collection[str] = (),
) -> tuple[str, str]:
    """Pick an import's title and author.

    Order: the user's entry; the processor result's top-level value; its
    ``metadata`` value (``process_pdf`` and ``process_ebook`` report only
    there); then ``fallback_title`` (the file stem, or the URL) and
    ``"Unknown"``.

    Args:
        result: The processor result built by ``parse_local_file_for_ingest``.
        user_title: The form's Title, ``entered()``-trimmed, or ``None``.
        user_author: The form's Author, likewise.
        fallback_title: The last resort.
        reject_titles: Not titles for this source -- its file name with its
            extension, which ``process_document`` reports for a document
            with no title of its own.

    Returns:
        ``(title, author)``.
    """
    metadata = result.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    title = user_title or _first_meaningful(
        (result.get("title"), metadata.get("title")), reject=reject_titles
    )
    author = user_author or _first_meaningful(
        (result.get("author"), metadata.get("author"))
    )
    return title or fallback_title, author or UNKNOWN_AUTHOR


def markdown_title_author(text: str) -> tuple[str | None, str | None]:
    """A Markdown file's own title and author.

    Title: front matter's ``title``, else the first ``#`` heading (ATX, or
    ``===``-underlined) outside fenced code. Author: front matter's
    ``author``/``authors`` (a list is joined with ", ").

    Args:
        text: The decoded file.

    Returns:
        ``(title, author)``; each ``None`` when the file has none.
    """
    front_matter, body = _split_front_matter(text)
    title = meaningful(front_matter.get("title")) or meaningful(_first_h1(body))
    return title, _front_matter_author(front_matter)


def _first_meaningful(
    values: Iterable[object], *, reject: Collection[str] = ()
) -> str | None:
    for value in values:
        text = meaningful(value, reject=reject)
        if text is not None:
            return text
    return None


def _split_front_matter(text: str) -> tuple[dict, str]:
    text = text.lstrip(_BOM)
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    for index in range(1, min(len(lines), _FRONT_MATTER_MAX_LINES + 1)):
        if lines[index].strip() in ("---", "..."):
            body = "\n".join(lines[index + 1 :])
            try:
                import yaml

                data = yaml.safe_load("\n".join(lines[1:index]))
            except Exception:  # malformed YAML is not a title source
                return {}, body
            if data is None or isinstance(data, dict):
                return data or {}, body
            # Text between two "---" lines that is not a YAML mapping (a
            # heading and a paragraph between thematic breaks) is not front
            # matter -- Pandoc's rule -- so its H1 stays in the body.
            return {}, text
    return {}, text


def _first_h1(body: str) -> str | None:
    fence: str | None = None
    previous = ""
    for line in body.splitlines():
        run = _FENCE.match(line)
        if fence is not None:
            # CommonMark: only a run of the opener's character, at least as
            # long, with nothing after it, closes the fence -- a ```python
            # line inside a ```` (or a bare ```) block is still code.
            if (
                run
                and run.group(1)[0] == fence[0]
                and len(run.group(1)) >= len(fence)
                and not run.group(2).strip()
            ):
                fence = None
            continue
        if run:
            fence = run.group(1)
            previous = ""
            continue
        atx = _ATX_H1.match(line)
        if atx:
            return atx.group(1)
        if previous.strip() and _SETEXT_H1_UNDERLINE.match(line):
            return previous.strip()
        previous = line
    return None


def _front_matter_author(front_matter: Mapping[str, Any]) -> str | None:
    for key in ("author", "authors"):
        value = front_matter.get(key)
        if isinstance(value, (list, tuple)):
            names = (
                meaningful(item.get("name") if isinstance(item, Mapping) else item)
                for item in value
            )
            value = ", ".join(name for name in names if name)
        elif isinstance(value, Mapping):
            value = value.get("name")
        author = meaningful(value)
        if author:
            return author
    return None
