"""TASK-34000.33 (L-20): with Title left blank, an import takes the document's own title.

Dev filled the title with the file stem before any processor ran, and read
processor metadata only as a fallback to that pre-filled value, so a PDF's
Title/Author metadata, a page's <title> and a Markdown file's first heading
never reached the Library. ``process_pdf`` reports title and author ONLY under
``result["metadata"]``; the fakes here use that real shape (the old fakes'
top-level ``title`` is what hid the defect).

CI shape (TASK-34000.33 ruling Q5): the real-PDF test (pymupdf) and the
``url`` arm of the user-wins test (trafilatura) are LOCAL EVIDENCE -- no PR CI
job installs those extras. The real-result-shape fake ``process_pdf`` tests
and the HTML/Markdown tests (HTML through the bs4 fallback there) are the
PR-CI pins for AC#1 / AC#8 "metadata titles".
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tldw_chatbook.Local_Ingestion.local_file_ingestion import (
    parse_local_file_for_ingest,
)

# ``document_titles`` is imported inside the three pure-function tests below,
# so on a tree without it the parse-level tests still run and show their RED.

# parse_local_file_for_ingest reads the media-ingestion defaults through the
# guarded config loader; under the per-test sandbox redirect that read fails
# closed with RecoveryRequired("raw_source_selection_changed") before any
# assertion runs (observed on this file's first run, CI-shaped -- the same
# trap test_html_article_text.py hit). This file never re-selects a config,
# so it keeps the bootstrap profile (Tests/conftest.py).
pytestmark = pytest.mark.bootstrap_profile

FIXTURES = Path(__file__).parent / "fixtures" / "import-docs"
HTML = FIXTURES / "web-page-spaced-repetition.html"
MARKDOWN = FIXTURES / "article-local-first.md"
PDF_TITLE = "Retrieval practice improves long-term retention"
PDF_AUTHOR = "R. Researcher"


def write_review_pdf(path: Path, *, title: str = PDF_TITLE, author: str = PDF_AUTHOR) -> Path:
    """The review's PDF, generated: one page of text plus Title/Author metadata."""
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "Retrieval practice improves long-term retention.", fontsize=12)
    page.insert_text((72, 96), "Testing yourself beats rereading for durable learning.", fontsize=11)
    document.set_metadata({"title": title, "author": author})
    document.save(str(path))
    document.close()
    return path


def _fake_process_pdf(calls: list, *, metadata_title: str = PDF_TITLE, metadata_author: str = PDF_AUTHOR):
    """A ``process_pdf`` stand-in with the REAL result shape.

    ``PDF_Processing_Lib.process_pdf`` resolves ``title_override`` ->
    document metadata -> filename stem and puts title/author ONLY under
    ``metadata``; this mirrors that, and nothing else.
    """

    def fake(**kwargs: Any) -> dict:
        calls.append(kwargs)
        stem = Path(kwargs["filename"]).stem
        return {
            "status": "Success",
            "content": "Retrieval practice improves long-term retention.",
            "keywords": [],
            "chunks": [],
            "analysis": "",
            "error": None,
            "warnings": [],
            "metadata": {
                "title": kwargs["title_override"] or metadata_title or stem,
                "author": kwargs["author_override"] or metadata_author or "Unknown",
                "raw": {"title": metadata_title, "author": metadata_author},
            },
        }

    return fake


def _pdf_stub(tmp_path: Path, name: str = "paper-retrieval-practice.pdf") -> Path:
    source = tmp_path / name
    source.write_bytes(b"%PDF-1.4 stub (process_pdf is faked)")
    return source


def test_blank_title_html_takes_its_title_tag():
    payload = parse_local_file_for_ingest(str(HTML), {})
    assert payload["title"] == "Spaced repetition, explained"
    assert payload["author"] == "N. Ahmed"


@pytest.mark.parametrize(
    ("head", "expected"),
    [
        ('<meta property="og:title" content="Open Graph title">', "Open Graph title"),
        ("", "Heading of the article"),
    ],
    ids=["og-title", "first-h1"],
)
def test_blank_title_html_falls_back_to_og_title_then_first_h1(tmp_path, head, expected):
    source = tmp_path / "untitled-page.html"
    source.write_text(
        f"<html><head>{head}</head><body><main><h1>Heading of the article</h1>"
        "<p>Body text that is long enough to be the article.</p></main></body></html>",
        encoding="utf-8",
    )
    assert parse_local_file_for_ingest(str(source), {})["title"] == expected


def test_blank_title_markdown_uses_its_first_h1():
    payload = parse_local_file_for_ingest(str(MARKDOWN), {})
    assert payload["title"] == "The case for local-first software"


def test_blank_title_markdown_prefers_front_matter(tmp_path):
    source = tmp_path / "notes.md"
    source.write_text(
        "---\ntitle: Front matter title\nauthor: F. Author\n---\n# A heading\n\nBody.\n",
        encoding="utf-8",
    )
    payload = parse_local_file_for_ingest(str(source), {})
    assert (payload["title"], payload["author"]) == ("Front matter title", "F. Author")


def test_blank_title_pdf_takes_metadata_title_and_author(tmp_path):
    """RED on dev: title_override was the stem, author 'Unknown'."""
    calls: list = []
    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
        _fake_process_pdf(calls),
    ):
        payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), {})

    assert calls[0]["title_override"] is None
    assert calls[0]["author_override"] is None
    assert (payload["title"], payload["author"]) == (PDF_TITLE, PDF_AUTHOR)


def test_blank_title_pdf_takes_metadata_from_a_real_pdf(tmp_path):
    """LOCAL EVIDENCE (skips in PR CI): the same through the real process_pdf
    and a real PDF -- the contract check for the fake above (needs the pdf extra)."""
    source = write_review_pdf(tmp_path / "paper-retrieval-practice.pdf")
    payload = parse_local_file_for_ingest(str(source), {})
    assert (payload["title"], payload["author"]) == (PDF_TITLE, PDF_AUTHOR)


@pytest.mark.parametrize("kind", ["pdf", "html", "markdown", "url"])
def test_user_entered_title_and_author_always_win(kind, tmp_path, monkeypatch):
    """RED on dev for ``url``: the page's own title beat what the user typed.

    The ``url`` arm is LOCAL EVIDENCE (skips in PR CI: URL imports need
    trafilatura); the other three arms run everywhere.
    """
    options = {"title": "Mine", "author": "Me"}
    if kind == "pdf":
        with patch(
            "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
            _fake_process_pdf([]),
        ):
            payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), options)
    elif kind == "html":
        payload = parse_local_file_for_ingest(str(HTML), options)
    elif kind == "markdown":
        payload = parse_local_file_for_ingest(str(MARKDOWN), options)
    else:
        pytest.importorskip("trafilatura")
        from Tests.Local_Ingestion.test_web_article_ingestion import (
            _allow_public_dns,
            _client_returning,
            _handler_for,
        )

        _allow_public_dns(monkeypatch)
        with patch(
            "httpx.Client",
            side_effect=_client_returning(_handler_for(HTML.read_bytes())),
        ):
            payload = parse_local_file_for_ingest(
                "https://example.com/spaced-repetition", options
            )
    assert (payload["title"], payload["author"]) == ("Mine", "Me")


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("plain-notes.txt", "Just text, no title anywhere.\n"),
        ("no-heading.md", "Paragraph only.\n\n## A second-level heading\n"),
        ("bare.html", "<html><body><p>No title, no heading.</p></body></html>"),
    ],
)
def test_filename_stem_is_only_the_last_resort(tmp_path, name, text):
    """Guard (green on dev): no document title -> the file stem, author Unknown."""
    source = tmp_path / name
    source.write_text(text, encoding="utf-8")
    payload = parse_local_file_for_ingest(str(source), {})
    assert payload["title"] == Path(name).stem
    assert payload["author"] == "Unknown"


@pytest.mark.parametrize(
    "junk", ["Untitled", "   ", "Microsoft Word - draft.docx", "paper-retrieval-practice.pdf"]
)
def test_placeholder_metadata_titles_fall_back_to_the_stem(tmp_path, junk):
    """Review Focus 2 (green on dev, which ignored metadata entirely)."""
    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
        _fake_process_pdf([], metadata_title=junk),
    ):
        payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), {})
    assert payload["title"] == "paper-retrieval-practice"


@pytest.mark.parametrize("placeholder", ["Untitled Document", "Document"])
def test_a_placeholder_html_title_gives_way_to_its_h1(tmp_path, placeholder):
    """Final review M2: the h1 is the title, not the stem or "Document"."""
    source = tmp_path / "saved-page.html"
    source.write_text(
        f"<html><head><title>{placeholder}</title></head><body><main>"
        "<h1>Heading of the article</h1>"
        "<p>Body text that is long enough to be the article.</p></main></body></html>",
        encoding="utf-8",
    )
    assert parse_local_file_for_ingest(str(source), {})["title"] == "Heading of the article"


@pytest.mark.parametrize(
    "name",
    # "Q3 report.docx": the space defeats the file-name pattern, so only the
    # source's own name (``reject_titles``) keeps it from being the title.
    ["report.docx", "Q3 report.docx"],
)
def test_a_document_without_a_title_keeps_the_stem_not_its_file_name(tmp_path, name):
    """Guard (green on dev): ``process_document`` reports ``os.path.basename``
    when a .docx has no title; that is not a title."""
    source = tmp_path / name
    source.write_bytes(b"PK stub (process_document is faked)")

    def fake_process_document(**kwargs: Any) -> dict:
        return {
            "content": "Report body.",
            "title": kwargs["title_override"] or name,
            "author": kwargs["author_override"] or "Unknown",
            "keywords": [],
            "chunks": [],
            "extraction_successful": True,
        }

    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_document",
        fake_process_document,
    ):
        payload = parse_local_file_for_ingest(str(source), {})
    assert payload["title"] == Path(name).stem


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("---\ntitle: Front matter title\nauthor: F. Author\n---\n# Heading\n", ("Front matter title", "F. Author")),
        ("# The case for local-first software\n\n*By A. Author, 2026*\n", ("The case for local-first software", None)),
        ("```python\n# not a heading\n```\n\n# Real heading\n", ("Real heading", None)),
        ("Setext title\n============\n\nBody.\n", ("Setext title", None)),
        (chr(0xFEFF) + "---\ntitle: With a BOM\nauthors: [A. One, B. Two]\n---\nBody\n", ("With a BOM", "A. One, B. Two")),
        ("---\ntitle: [unclosed\n---\n# Fallback heading\n", ("Fallback heading", None)),
        ("~~~\n# fenced\n~~~\n## Second level only\n", (None, None)),
        ("No heading at all.\n", (None, None)),
        # A fence closes only on a run of its own character at least as long
        # as the opener, with nothing after it (CommonMark): a README showing
        # a code block inside a ```` block, or a ```python line inside a ```
        # block, keeps its "# comment" inside the code.
        ("````markdown\n```python\n# code comment\n```\n````\n\n# Real heading\n", ("Real heading", None)),
        ("```\n```python\n# code comment\n```\n\n# Real heading\n", ("Real heading", None)),
        # Two "---" lines around text that is not a YAML mapping are thematic
        # breaks, not front matter (Pandoc's rule): the H1 between them stays.
        ("---\n# Real title\nSome text\n---\nMore\n", ("Real title", None)),
        # Front matter holding only a YAML comment is still front matter.
        ("---\n# just a yaml comment\n---\n# Real heading\n", ("Real heading", None)),
        # A backtick run whose "info string" holds a backtick is inline code,
        # not a fence (CommonMark); a single backtick never opens one, and a
        # tilde fence's info string may hold backticks.
        ("```js``` is inline code\n\n# Title after\n", ("Title after", None)),
        ("`x` starts this line\n\n# Title after\n", ("Title after", None)),
        ("~~~ `quoted` info\n# code comment\n~~~\n\n# Title after\n", ("Title after", None)),
    ],
    ids=[
        "front-matter", "atx", "fenced-hash", "setext", "bom-authors", "bad-yaml", "no-h1", "none",
        "nested-fence", "info-string-in-fence", "thematic-break-first", "comment-only-front-matter",
        "inline-code-at-line-start", "single-backtick-inline-code", "tilde-fence-backtick-info",
    ],
)
def test_markdown_title_prefers_front_matter_then_first_h1(text, expected):
    """Review Focus 3."""
    from tldw_chatbook.Local_Ingestion.document_titles import markdown_title_author

    assert markdown_title_author(text) == expected


@pytest.mark.parametrize(
    "value",
    [
        "Untitled", "untitled document", " ", "Unknown", "draft.docx", "Microsoft Word - draft.docx", "paper.pdf", None, 7,
        # Word's PDF export keeps the file's spaces after its prefix.
        "Microsoft Word - Quarterly report v2.docx",
        # Final review M2: editor and site defaults (Emmet's "Document").
        "Document", "HOME", "index",
    ],
)
def test_meaningful_rejects_placeholders_and_file_names(value):
    from tldw_chatbook.Local_Ingestion.document_titles import meaningful

    assert meaningful(value) is None


def test_meaningful_keeps_real_titles_and_collapses_whitespace():
    from tldw_chatbook.Local_Ingestion.document_titles import meaningful

    assert meaningful("  Node.js   in practice ") == "Node.js in practice"
    # Spaces before an extension read as a title, not a file name, without
    # Word's prefix in front.
    assert meaningful("Converting .md to .html") == "Converting .md to .html"
    assert meaningful("Retrieval practice", reject=("report.docx",)) == "Retrieval practice"
    assert meaningful("report.docx", reject=("report.docx",)) is None


# -- Fix round 1 (TASK-34000.33 Task 4 review) ------------------------------


class _RegexSpy:
    """A compiled pattern that records every string it is handed."""

    def __init__(self, pattern: re.Pattern, seen: list[str]) -> None:
        self._pattern = pattern
        self._seen = seen

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._pattern, name)
        if not callable(attribute):
            return attribute

        def recorded(*args: Any, **kwargs: Any) -> Any:
            self._seen.extend(arg for arg in args if isinstance(arg, str))
            return attribute(*args, **kwargs)

        return recorded


class _ReModuleSpy:
    """The ``re`` module as ``document_titles`` sees it, recording the strings
    any call is handed (so an inline ``re.match(...)`` is seen too)."""

    def __init__(self, seen: list[str]) -> None:
        self._seen = seen

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(re, name)
        if name == "compile":
            return lambda *args, **kwargs: _RegexSpy(re.compile(*args, **kwargs), self._seen)
        if not callable(attribute) or isinstance(attribute, type):
            return attribute

        def recorded(*args: Any, **kwargs: Any) -> Any:
            self._seen.extend(arg for arg in args if isinstance(arg, str))
            return attribute(*args, **kwargs)

        return recorded


_LONG_RUN = 20_000


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# a" + " " * _LONG_RUN + "x\n", "a x"),
        ("Long" + " " * _LONG_RUN + "title\n" + "=" * _LONG_RUN + "\n", "Long title"),
        ("~~~" + "~" * _LONG_RUN + "\n# code\n" + "~" * (_LONG_RUN + 3) + "\n# After\n", "After"),
        ("# Closing run " + "#" * _LONG_RUN + "\n", "Closing run"),
    ],
    ids=["atx-whitespace-run", "setext-runs", "fence-runs", "atx-closing-run"],
)
def test_no_regular_expression_is_handed_a_document_line(monkeypatch, text, expected):
    """Review Minor 1 (fix round 1): the heading scan is linear in the line.

    The ATX pattern ``#[ \\t]+(.+?)(?:[ \\t]+#+)?[ \\t]*$`` backtracked
    quadratically on a long whitespace run inside a heading (20,000 spaces:
    2.27 s; 100,000 about a minute, on a parse thread nothing interrupts).
    Lines are now read with ``str`` methods only. Pinned structurally, not by
    the clock: every string handed to a regex in ``document_titles`` is
    recorded, and none is a document line -- a regex sees only the
    whitespace-collapsed candidate title.
    """
    from tldw_chatbook.Local_Ingestion import document_titles

    seen: list[str] = []
    for name, value in list(vars(document_titles).items()):
        if isinstance(value, re.Pattern):
            monkeypatch.setattr(document_titles, name, _RegexSpy(value, seen))
    monkeypatch.setattr(document_titles, "re", _ReModuleSpy(seen))

    assert document_titles.markdown_title_author(text) == (expected, None)
    longest = max(seen, key=len, default="")
    assert len(longest) < 1_000, (len(longest), longest[:40])
    # The control: the spy is live, and what it saw was the candidate title.
    assert expected in seen, seen


_LONG_TITLE = "Notes " + " ".join(f"section{index}" for index in range(150))


def _form_cap(text: str) -> str:
    """The Import form's own Title truncation: ``sanitize_string`` cuts at
    ``max_length=300`` and ``safe_text`` strips."""
    return text[:300].strip()


@pytest.mark.parametrize("kind", ["markdown", "html", "pdf"])
def test_a_document_title_is_cut_at_the_forms_300_characters(kind, tmp_path):
    """Review Minor 5 (fix round 1): a typed Title is capped at 300
    characters by the form; a <title>, an H1 line or a PDF title reached
    ``Media.title`` at any length."""
    assert len(_LONG_TITLE) > 1_000
    if kind == "pdf":
        with patch(
            "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_pdf",
            _fake_process_pdf([], metadata_title=_LONG_TITLE),
        ):
            payload = parse_local_file_for_ingest(str(_pdf_stub(tmp_path)), {})
    else:
        source = tmp_path / ("long.md" if kind == "markdown" else "long.html")
        source.write_text(
            f"# {_LONG_TITLE}\n\nBody.\n"
            if kind == "markdown"
            else f"<html><head><title>{_LONG_TITLE}</title></head>"
            "<body><main><p>Body text of the page.</p></main></body></html>",
            encoding="utf-8",
        )
        payload = parse_local_file_for_ingest(str(source), {})
    assert payload["title"] == _form_cap(_LONG_TITLE)
    assert len(payload["title"]) <= 300


@pytest.mark.parametrize("kind", ["markdown", "html"])
def test_whitespace_only_title_and_author_count_as_blank(kind, tmp_path):
    """Review Minor 6 (fix round 1): a Title or Author of only whitespace is
    left blank, so the document's own values are used (dev stored the
    whitespace as the title)."""
    options = {"title": "   ", "author": " \t "}
    if kind == "markdown":
        source = tmp_path / "notes.md"
        source.write_text(
            "---\ntitle: Front matter title\nauthor: F. Author\n---\n# A heading\n\nBody.\n",
            encoding="utf-8",
        )
        expected = ("Front matter title", "F. Author")
    else:
        source = HTML
        expected = ("Spaced repetition, explained", "N. Ahmed")
    payload = parse_local_file_for_ingest(str(source), options)
    assert (payload["title"], payload["author"]) == expected


def test_an_ebook_takes_its_metadata_title_and_author(tmp_path):
    """Review Minor 6 (fix round 1): ``process_epub`` reports title and
    author ONLY under ``metadata`` (title_override -> the book's DC:title ->
    the stem); this fake mirrors that shape. Dev passed the stem as the
    override, so the book's own title never won."""
    source = tmp_path / "field-guide.epub"
    source.write_bytes(b"PK stub (process_ebook is faked)")
    calls: list = []

    def fake_process_ebook(**kwargs: Any) -> dict:
        calls.append(kwargs)
        return {
            "status": "Success",
            "input_ref": kwargs["file_path"],
            "media_type": "ebook",
            "content": "Chapter one.",
            "metadata": {
                "title": kwargs["title_override"] or "A Field Guide to Memory",
                "author": kwargs["author_override"] or "E. Author",
                "raw": {},
                "source_filename": source.name,
            },
            "chunks": None,
            "analysis": None,
            "keywords": [],
            "error": None,
            "warnings": [],
        }

    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_ebook",
        fake_process_ebook,
    ):
        payload = parse_local_file_for_ingest(str(source), {})
    assert (calls[0]["title_override"], calls[0]["author_override"]) == (None, None)
    assert (payload["title"], payload["author"]) == ("A Field Guide to Memory", "E. Author")


def test_a_word_document_takes_its_core_properties_title_and_author(tmp_path):
    """Review Minor 6 (fix round 1): ``process_document`` reports a .docx's
    core-properties title and author at the top level."""
    source = tmp_path / "team-handbook.docx"
    source.write_bytes(b"PK stub (process_document is faked)")
    calls: list = []

    def fake_process_document(**kwargs: Any) -> dict:
        calls.append(kwargs)
        return {
            "content": "Handbook body.",
            "title": kwargs["title_override"] or "Team Handbook 2026",
            "author": kwargs["author_override"] or "H. Writer",
            "keywords": [],
            "chunks": [],
            "extraction_successful": True,
        }

    with patch(
        "tldw_chatbook.Local_Ingestion.local_file_ingestion.process_document",
        fake_process_document,
    ):
        payload = parse_local_file_for_ingest(str(source), {})
    assert (calls[0]["title_override"], calls[0]["author_override"]) == (None, None)
    assert (payload["title"], payload["author"]) == ("Team Handbook 2026", "H. Writer")
