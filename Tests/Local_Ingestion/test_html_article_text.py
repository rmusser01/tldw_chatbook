"""TASK-34000.33 (L-21): a local HTML import keeps the article, not the site.

The review's page (``fixtures/import-docs/web-page-spaced-repetition.html``,
rebuilt from ``Docs/QA/notes-library-ux-review-2026-10-02/verify/nl-vb-8/
08-html-reader-160x45.txt``) was stored with its heading twice, its table one
cell per line and its footer navigation at the end -- and that footer then
surfaced in search. Each test runs through trafilatura (the ``websearch``
extra) and through the built-in fallback.

CI shape (TASK-34000.33 ruling Q5): PR CI installs ``-e .`` only, so the
``trafilatura`` arms and ``test_same_page_from_file_and_url...`` are LOCAL
EVIDENCE (this venv, and the release workflow) and skip there. The
``fallback`` arms run everywhere and are the PR-CI pins for AC#2's first
sentence (no chrome, heading once, table rows whole) and for AC#3.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

# The URL arms reuse that file's fake transport; renaming these helpers there
# turns every node here red at collection.
from Tests.Local_Ingestion.test_web_article_ingestion import (
    _allow_public_dns,
    _client_returning,
    _handler_for,
)
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
from tldw_chatbook.Local_Ingestion import html_article_text
from tldw_chatbook.Local_Ingestion.local_file_ingestion import (
    parse_local_file_for_ingest,
    persist_parsed_media,
)
from tldw_chatbook.Local_Ingestion.web_article_ingestion import (
    extract_article_for_ingest,
)
from tldw_chatbook.RAG_Search.ingestion_indexing import media_document
from tldw_chatbook.Utils import optional_deps

# parse_local_file_for_ingest reads the media-ingestion defaults (and the
# chunker its [Chunking] table) through the guarded config loader; under the
# per-test sandbox redirect that read fails closed with
# RecoveryRequired("raw_source_selection_changed") before any assertion runs
# (observed on this file's first run, local and CI-shaped). This file never
# re-selects a config, so it keeps the bootstrap profile (Tests/conftest.py).
pytestmark = pytest.mark.bootstrap_profile

FIXTURE = (
    Path(__file__).parent / "fixtures" / "import-docs" / "web-page-spaced-repetition.html"
)
HEADING = "Spaced repetition, explained"
BODY = "Spaced repetition schedules reviews just before you would forget."
BOILERPLATE = (
    "Site navigation that should be stripped",
    "About us",
    "Related posts you might like",
)
ARTICLE_WITH_ITS_OWN_HEADER = """<!doctype html><html><head>
<title>Field notes | Example Blog</title></head><body>
<header><a href="/">Example Blog</a><nav><a href="/a">Archive</a></nav></header>
<main><article>
<header><h1>Field notes on sleep</h1><p>By J. Writer</p></header>
<p>Sleep consolidates what you learned during the day, so a short night undoes study time.</p>
<p>Naps help too, as long as they stay short and early in the afternoon.</p>
</article></main>
<footer>Copyright Example Blog</footer>
</body></html>"""

# Review I-1 probe pages: text trafilatura only recovers with its default
# MIN_EXTRACTED_SIZE rescues on (div text blocks; a second <article>).
LEAD = (
    "Spaced repetition is a learning technique in which reviews of material are "
    "scheduled at increasing intervals, so that each review lands just before the "
    "learner would otherwise forget. It has been studied for more than a century, "
    "and the effect it relies on is one of the most robust findings in cognitive "
    "psychology. This page collects three short notes about using it every day."
)
DIV_BLOCKS = (
    "First note: keep each review session short, ten minutes is plenty for most decks.",
    "Second note: grade yourself honestly, because a generous grade hides a weak card.",
    "Third note: add new cards in small batches so the daily review load stays steady.",
)
LEAD_AND_DIV_BLOCKS_PAGE = (
    "<!doctype html><html><head><title>Daily notes</title></head><body><main>"
    f"<p>{LEAD}</p>" + "".join(f"<div>{block}</div>" for block in DIV_BLOCKS)
    + "</main></body></html>"
)
POST_ONE = (
    "Post one: the first entry explains how the interval doubles after each "
    "successful review."
)
POST_TWO = (
    "Post two: the second entry explains why a failed review resets the "
    "interval to one day."
)
TWO_ARTICLES_PAGE = (
    "<!doctype html><html><head><title>Journal</title></head><body>"
    f"<article><h2>First entry</h2><p>{POST_ONE}</p></article>"
    f"<article><h2>Second entry</h2><p>{POST_TWO}</p></article>"
    "</body></html>"
)

# Review I-2 pages: ASP.NET WebForms wraps the whole body in one <form>.
WEBFORMS_TEXT = (
    "Real article text from a page that ASP.NET WebForms wrapped in one form, "
    "so every word of it sits inside that form element.",
    "A saved copy of such a page is an ordinary local HTML file, and its "
    "second paragraph has to survive the import just like the first one does.",
)
WEBFORMS_PAGE = f"""<!doctype html><html><head><title>Post | Example Intranet</title></head><body>
<form id="form1" method="post" action="./post.aspx">
<input type="hidden" name="__VIEWSTATE" value="dDwtMTA4MTY">
<header><a href="/">Example Intranet</a><nav><a href="/news">Newsroom index</a></nav></header>
<main><article><h1>Post</h1>
<p>{WEBFORMS_TEXT[0]}</p>
<p>{WEBFORMS_TEXT[1]}</p>
</article></main>
<footer>Intranet footer links</footer>
</form></body></html>"""
FORM_ONLY_TEXT = (
    "Body text of a page with no semantic tags at all, wrapped in one form "
    "like every WebForms page."
)
FORM_ONLY_PAGE = f"""<!doctype html><html><head><title>Doc</title></head><body>
<form id="form1"><div><h1>Doc</h1>
<p>{FORM_ONLY_TEXT}</p>
<input type="text" name="q"><button type="submit">Search the archive</button>
</div></form></body></html>"""
# Everything readable sits in the page-level <header> that pruning removes.
HEADER_ONLY_TEXT = "Reach the study group at the library desk on weekday mornings."
HEADER_ONLY_PAGE = f"""<!doctype html><html><head><title>Card</title>
<script>var tracked = 1;</script></head><body>
<header><h1>Contact card</h1><p>{HEADER_ONLY_TEXT}</p></header>
<script>trackPageView();</script>
</body></html>"""

# Review Task-4 contract: an inline SVG's <title> is an icon label, not the page's.
SVG_SPRITE_BEFORE_HEAD = """<!doctype html><html>
<svg style="display:none"><symbol id="icon-menu"><title>Menu</title><path d="M0 0h16v2H0z"/></symbol></svg>
<head><title>Field guide to tables</title></head><body>
<main><h1>Tables, row by row</h1><p>Each row of a table stays on one line when imported.</p></main>
</body></html>"""
SVG_ICON_AND_NO_TITLE = """<!doctype html><html><head><meta charset="utf-8"></head><body>
<button><svg width="16" height="16"><title>Menu</title><path d="M0 0h16v2H0z"/></svg></button>
<main><h1>Tables, row by row</h1><p>Each row of a table stays on one line when imported.</p></main>
</body></html>"""


@pytest.fixture(params=["trafilatura", "fallback"])
def extractor(request, monkeypatch) -> str:
    """Run one extraction arm; the payload's ``html_extractor`` proves which ran.

    The ``trafilatura`` arm is LOCAL EVIDENCE (skips in PR CI).
    """
    if request.param == "trafilatura":
        pytest.importorskip("trafilatura")
    else:
        real = optional_deps.get_safe_import

        def without_trafilatura(module_name, feature_name=None):
            if module_name == "trafilatura":
                return None
            return real(module_name, feature_name)

        monkeypatch.setattr(optional_deps, "get_safe_import", without_trafilatura)
    return request.param


def _parse_fixture(options: dict | None = None) -> dict:
    return parse_local_file_for_ingest(str(FIXTURE), dict(options or {}))


def test_local_html_drops_nav_header_footer_and_aside(extractor):
    payload = _parse_fixture()
    for chrome in BOILERPLATE:
        assert chrome not in payload["content"], (chrome, payload["content"])
    # Once: trafilatura's default MIN_EXTRACTED_SIZE (250) re-appends a short
    # article's paragraphs and table in a second pass.
    assert payload["content"].count(BODY) == 1, payload["content"]
    assert payload["metadata"]["html_extractor"] == extractor


def test_local_html_main_heading_appears_once(extractor):
    assert _parse_fixture()["content"].count(HEADING) == 1


def test_local_html_table_rows_keep_cells_on_one_line(extractor):
    lines = [line.strip() for line in _parse_fixture()["content"].splitlines()]
    for row in ("| Interval | Days |", "| 1 | 1 |", "| 2 | 3 |"):
        assert row in lines, lines


def test_an_article_keeps_the_heading_inside_its_own_header(extractor, tmp_path):
    """Review Focus 1: only PAGE-level header/footer are chrome."""
    source = tmp_path / "field-notes.html"
    source.write_text(ARTICLE_WITH_ITS_OWN_HEADER, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    assert content.count("Field notes on sleep") == 1, content
    assert "Sleep consolidates" in content
    assert "Copyright Example Blog" not in content
    assert "Archive" not in content


def test_same_page_from_file_and_url_yields_equivalent_text(monkeypatch):
    """AC#2: one extraction, so the same bytes read the same either way.

    LOCAL EVIDENCE (skips in PR CI): URL imports keep requiring trafilatura.
    """
    pytest.importorskip("trafilatura")
    _allow_public_dns(monkeypatch)
    with patch(
        "httpx.Client",
        side_effect=_client_returning(_handler_for(FIXTURE.read_bytes())),
    ):
        from_url = extract_article_for_ingest("https://example.com/spaced-repetition", {})

    from_file = _parse_fixture()

    assert from_url["content"].strip() == from_file["content"].strip()
    assert "| 1 | 1 |" in from_url["content"], "URL imports dropped the table"


def test_search_evidence_from_a_local_html_import_carries_no_boilerplate(
    extractor, tmp_path
):
    """AC#3: chunks, the RAG index document and keyword search all come from
    the stored content, so clean content keeps chrome out of every one."""
    payload = _parse_fixture({"chunk_options": {}})
    chunks = payload["chunks"] or []
    assert chunks, "Chunk content ON must store chunks for an HTML import"
    for chunk in chunks:
        for chrome in BOILERPLATE:
            assert chrome not in chunk["text"], chunk["text"]

    media_db = MediaDatabase(str(tmp_path / "media.db"), client_id="html-evidence")
    try:
        media_id, _uuid, _message = persist_parsed_media(
            payload, media_db, generate_embeddings=False
        )
        document = media_document(media_db.get_media_by_id(media_id))
        for chrome in BOILERPLATE:
            assert chrome not in document["content"]
        rows, total = media_db.search_media_db(
            search_query="stripped", search_fields=["title", "content"]
        )
        assert total == 0, rows
    finally:
        media_db.close_connection()


@pytest.mark.parametrize(
    ("page", "blocks"),
    [
        (LEAD_AND_DIV_BLOCKS_PAGE, (LEAD, *DIV_BLOCKS)),
        (TWO_ARTICLES_PAGE, (POST_ONE, POST_TWO)),
    ],
    ids=["p-lead-and-div-blocks", "two-articles-no-main"],
)
def test_url_import_keeps_every_block_of_the_page(monkeypatch, page, blocks):
    """Review I-1: trafilatura's MIN_EXTRACTED_SIZE rescues stay on.

    Lowering the minimum to stop a short page's second "wild text" pass
    also switched off the passes that recover ``<div>`` text and a second
    ``<article>``: the import reported success with the text gone. Each
    block is kept, and kept once (the repeat is removed afterwards).

    LOCAL EVIDENCE (skips in PR CI): URL imports keep requiring trafilatura.
    """
    pytest.importorskip("trafilatura")
    _allow_public_dns(monkeypatch)
    with patch(
        "httpx.Client",
        side_effect=_client_returning(_handler_for(page.encode("utf-8"))),
    ):
        content = extract_article_for_ingest("https://example.com/notes", {})["content"]

    for block in blocks:
        assert content.count(block) == 1, (block, content)


def test_drop_repeated_blocks_removes_only_a_repeated_block():
    """Review I-1, the CI pin for the dedupe: a block that repeats an
    earlier one goes (whitespace aside); a short separator, rows inside one
    table and lines inside one fenced code block stay."""
    paragraph = "Each successful retrieval strengthens the memory trace."
    rewrapped = paragraph.replace(" the memory", "\nthe memory")
    table = "| Interval | Days |\n|---|---|\n| 1 | 1 |\n| 1 | 1 |"
    code = (
        "```python\n"
        "total = add_up_the_values(values)\n"
        "\n"
        "total = add_up_the_values(values)\n"
        "```"
    )
    text = "\n\n".join(
        [paragraph, "* * *", table, "* * *", code, rewrapped, table]
    )

    assert html_article_text.drop_repeated_blocks(text) == "\n\n".join(
        [paragraph, "* * *", table, "* * *", code]
    )


def test_a_form_wrapped_page_keeps_its_article(extractor, tmp_path):
    """Review I-2: a WebForms page wraps the whole body in one <form>.

    The fallback deleted the form with the article inside it, so the import
    failed ("No text could be extracted") where dev stored the text. The
    form is unwrapped now; only its controls go.
    """
    source = tmp_path / "post.html"
    source.write_text(WEBFORMS_PAGE, encoding="utf-8")

    payload = parse_local_file_for_ingest(str(source), {})

    content = payload["content"]
    assert content.count("# Post") == 1, content
    for paragraph in WEBFORMS_TEXT:
        assert content.count(paragraph) == 1, (paragraph, content)
    for chrome in ("Example Intranet", "Newsroom index", "Intranet footer links"):
        assert chrome not in content, (chrome, content)
    assert payload["metadata"]["html_extractor"] == extractor


def test_a_form_wrapped_page_without_semantic_tags_keeps_its_body(
    extractor, tmp_path
):
    """Review I-2, second shape: no <main>, <article>, <header> or <footer>."""
    source = tmp_path / "doc.html"
    source.write_text(FORM_ONLY_PAGE, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    assert content.count(FORM_ONLY_TEXT) == 1, content
    if extractor == "fallback":
        # The built-in reader drops form controls; trafilatura keeps a
        # button's label as text, which is its own call.
        assert "Search the archive" not in content, content


def test_a_page_with_nothing_left_after_pruning_keeps_its_visible_text(
    extractor, tmp_path
):
    """Review I-2 safety net: pruning page chrome never stores less than dev.

    Everything readable here sits in the page-level <header>. Both arms end
    in the built-in reader (trafilatura finds nothing once the header is
    pruned), which falls back to the page's visible text, scripts excluded.
    """
    source = tmp_path / "card.html"
    source.write_text(HEADER_ONLY_PAGE, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    assert HEADER_ONLY_TEXT in content, content
    assert "trackPageView" not in content and "tracked" not in content, content


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        (SVG_SPRITE_BEFORE_HEAD, "Field guide to tables"),
        (SVG_ICON_AND_NO_TITLE, "Tables, row by row"),
    ],
    ids=["sprite-before-head-title", "icon-and-no-title"],
)
def test_the_page_title_is_never_an_inline_svg_title(extractor, page, expected):
    """Review Task-4 contract: ``HtmlArticle.title`` is the document head's
    ``<title>`` (then og:title, then the first h1), never an SVG icon's."""
    article = html_article_text.extract_html_article(page)

    assert article.title == expected
