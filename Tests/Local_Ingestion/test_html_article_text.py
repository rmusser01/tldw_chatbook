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
<select name="scope"><option>All archives</option><option>This year only</option></select>
<textarea name="note">Type your note here</textarea>
<input type="text" name="q" value="prefilled query"><button type="submit">Search</button>
</div></form></body></html>"""
FORM_CONTROL_TEXT = ("All archives", "This year only", "Type your note here")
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

# Re-review N-1 pages: blocks the page itself shows twice. The long pages get
# no wild-text pass (nothing to deduplicate); the short one gets one.
CODE_HTML = "<pre><code>total = add_up_the_values(values)\nprint(total)</code></pre>"
CODE_MD = "```\ntotal = add_up_the_values(values)\nprint(total)\n```"
CALLOUT = "Note: back up your deck before you change the scheduler settings."
_IDENTICAL_TABLE = (
    "<table><tr><th>Interval</th><th>Days</th></tr><tr><td>1</td><td>1</td></tr></table>"
)


def _article_page(body: str) -> str:
    return (
        "<!doctype html><html><head><title>T</title></head><body><main><article>"
        f"{body}</article></main></body></html>"
    )


LONG_CODE_PAGE = _article_page(
    f"<h1>Guide</h1><p>{LEAD}</p><h2>Setup</h2><p>Run this once to set the total:</p>"
    f"{CODE_HTML}<h2>Usage</h2><p>Run the same line again after each import:</p>{CODE_HTML}"
)
LONG_CALLOUT_PAGE = _article_page(
    f"<h1>Guide</h1><p>{LEAD}</p><h2>Setup</h2><p>{CALLOUT}</p><p>Then pick a deck.</p>"
    f"<h2>Usage</h2><p>{CALLOUT}</p><p>Then review daily.</p>"
)
LONG_TABLES_PAGE = _article_page(
    f"<h1>Guide</h1><p>{LEAD}</p><h2>A</h2>{_IDENTICAL_TABLE}<h2>B</h2>{_IDENTICAL_TABLE}"
)
SHORT_CODE_PAGE = _article_page(
    f"<h2>Setup</h2><p>Run this once:</p>{CODE_HTML}"
    f"<h2>Usage</h2><p>Then again:</p>{CODE_HTML}"
)

# Re-review N-2 pages: the first <main>/<article> is image-only, so the
# built-in reader's root is empty while the pruned page still has the text.
SITE_CHROME = ("SiteBrand", "NavArchive", "FooterCopyright")
_SITE_HEADER = (
    "<header><a href='/'>SiteBrand</a><nav><a href='/a'>NavArchive</a></nav></header>"
)
_SITE_FOOTER = "<footer><p>FooterCopyright line</p></footer>"
STORY_TEXT = (
    "The real article text lives in a section beside the main element, and it "
    "is long enough to read."
)
IMAGE_ONLY_MAIN_PAGE = (
    f"<html><head><title>T</title></head><body>{_SITE_HEADER}"
    "<main><img src='hero.png' alt=''></main>"
    f"<section><h2>Story</h2><p>{STORY_TEXT}</p></section>{_SITE_FOOTER}</body></html>"
)
IMAGE_ONLY_FIRST_ARTICLE_PAGE = (
    f"<html><head><title>T</title></head><body>{_SITE_HEADER}"
    "<article><a href='/p'><img src='x.png' alt=''></a></article>"
    f"<article><h2>Post</h2><p>{STORY_TEXT}</p></article>{_SITE_FOOTER}</body></html>"
)
# Task 3 review Minor 1 (taken in Task 4's fix round 1): no <main>, two
# <article> siblings, site chrome around them.
TWO_ARTICLES_WITH_CHROME_PAGE = (
    f"<!doctype html><html><head><title>Journal</title></head><body>{_SITE_HEADER}"
    f"<article><h2>First entry</h2><p>{POST_ONE}</p></article>"
    f"<article><h2>Second entry</h2><p>{POST_TWO}</p></article>"
    f"<aside><p>AsideRelatedPosts</p></aside>{_SITE_FOOTER}</body></html>"
)

# Round-2 re-review Minor 2: no <title>, and the h1 sits outside the pruned
# root (an image-only <main>; a Pandoc-style page-level title block).
NO_TITLE_IMAGE_ONLY_MAIN_PAGE = (
    f"<html><head><meta charset='utf-8'></head><body>{_SITE_HEADER}"
    "<main><img src='hero.png' alt=''></main>"
    f"<section><h1>Story heading</h1><p>{STORY_TEXT}</p></section>{_SITE_FOOTER}"
    "</body></html>"
)
NO_TITLE_TITLE_BLOCK_PAGE = (
    "<html><head><meta charset='utf-8'></head><body>"
    "<header id='title-block-header'><h1 class='title'>Notes on spaced repetition</h1>"
    "<p class='author'>N. Ahmed</p></header>"
    f"<p>{LEAD}</p></body></html>"
)

# Re-review Minor 1: a WAI-ARIA accordion puts each question in a <button>.
ACCORDION_QUESTIONS = (
    "Can I import a whole folder of HTML files?",
    "Do web page imports need the websearch extra?",
)
ACCORDION_PAGE = (
    "<!doctype html><html><head><title>FAQ</title></head><body>"
    f"{_SITE_HEADER}<main><h1>Import questions</h1>"
    f"<h3><button aria-expanded='false' aria-controls='a1'>{ACCORDION_QUESTIONS[0]}</button></h3>"
    "<div id='a1'><p>Yes, every file in the folder becomes its own entry in the library.</p></div>"
    f"<h3><button aria-expanded='false' aria-controls='a2'>{ACCORDION_QUESTIONS[1]}</button></h3>"
    "<div id='a2'><p>Yes, a URL import still needs trafilatura, which the websearch "
    "extra installs.</p></div>"
    f"</main>{_SITE_FOOTER}</body></html>"
)


# Final review I-1: prose paragraphs that merely START with a call-to-action
# word. The line filter dropped each one whole (both arms); only a short
# standalone line is a call to action.
PROSE_STARTING_WITH_CTA_WORDS = (
    "Sign up for an account first, then open Settings and choose the plan that "
    "fits your team and its budget.",
    "Read more carefully than you think you need to: the scheduler settings "
    "change how often each card returns.",
    "Newsletter issues from the last three years become searchable once the "
    "import of each issue has finished.",
)
SHORT_CALL_TO_ACTION = "Sign up now"
PROSE_CTA_PAGE = (
    "<!doctype html><html><head><title>Getting started</title></head><body><main>"
    "<h1>Getting started</h1>"
    + "".join(f"<p>{paragraph}</p>" for paragraph in PROSE_STARTING_WITH_CTA_WORDS)
    + f"<p>{SHORT_CALL_TO_ACTION}</p><p>Everything else is optional.</p>"
    "</main></body></html>"
)
# Final review M1: a <header> inside one of several sibling <section>s holds
# that section's heading -- section-level, not page chrome.
SECTION_TEXT = (
    "Methods first: each participant reviewed forty cards a day for six weeks "
    "on a fixed schedule.",
    "Results second: recall after a month was higher for the spaced group than "
    "for the massed group.",
)
SECTION_HEADER_PAGE = (
    "<!doctype html><html><head><title>Study report</title></head><body>"
    f"{_SITE_HEADER}"
    "<section><header><h2>Part one: methods</h2></header>"
    f"<p>{SECTION_TEXT[0]}</p></section>"
    "<section><header><h2>Part two: results</h2></header>"
    f"<p>{SECTION_TEXT[1]}</p><footer><p>Table 2 holds the raw counts.</p></footer>"
    "</section>"
    f"{_SITE_FOOTER}</body></html>"
)
ARTICLE_HEADER_STORY_PAGE = (
    "<!doctype html><html><head><title>Story | Example</title></head><body>"
    "<article><header><h1>Story</h1><p class=byline>By A. Reporter</p></header>"
    "<p>The body of the story is long enough to read as an article, and it "
    f"follows the byline.</p><p>{LEAD}</p></article></body></html>"
)
# Final review round 2, N-1: a theme wraps the whole page -- site header,
# content and site footer -- in one <section>. That section is a page
# wrapper, not a content division, so its header and footer stay chrome.
WRAPPER_CHROME = ("SiteBrand", "NavArchive", "Tagline of the site", "Copyright SiteBrand")
WRAPPER_TEXT = (
    "Recall improves when each review is spaced out, because a little forgetting "
    "makes the next retrieval do more work."
)


def _section_wrapped_page(content: str) -> str:
    return (
        "<!doctype html><html><head><title>Post title | SiteBrand</title></head><body>"
        "<section class='page'><header class='site-header'><a href='/'>SiteBrand</a>"
        "<nav><a href='/a'>NavArchive</a></nav><p>Tagline of the site</p></header>"
        f"{content}<footer><p>Copyright SiteBrand 2026</p></footer></section>"
        "</body></html>"
    )


# Short, as in the review's probe: trafilatura's wild-text pass then reads the
# unpruned wrapper header ("Tagline of the site") even with <main> present.
_WRAPPED_CONTENT = f"<h1>Post title</h1><p>{WRAPPER_TEXT}</p>"
SECTION_WRAPPED_MAIN_PAGE = _section_wrapped_page(f"<main>{_WRAPPED_CONTENT}</main>")
SECTION_WRAPPED_PLAIN_PAGE = _section_wrapped_page(_WRAPPED_CONTENT)
# Long enough that trafilatura reads <main> without its short-page passes.
SECTION_WRAPPED_LONG_MAIN_PAGE = _section_wrapped_page(
    f"<main>{_WRAPPED_CONTENT}<p>{LEAD}</p></main>"
)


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
    # trafilatura's wild-text pass re-appends the byline on this short page.
    assert content.count("By J. Writer") == 1, content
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


def test_drop_repeated_blocks_keeps_as_many_copies_as_the_page_shows():
    """Review I-1/N-1, the CI pin for the dedupe: a block appears no more
    often than the page itself shows it. A replayed paragraph (rewrapped),
    table and byline go; ``Yes.`` the page shows twice keeps two copies; a
    separator, rows inside one table and lines inside one fenced code block
    are never compared."""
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
    html = (
        "<html><head><title>Notes</title></head><body><main>"
        f"<p>{paragraph}</p><hr>"
        "<table><tr><th>Interval</th><th>Days</th></tr>"
        "<tr><td>1</td><td>1</td></tr><tr><td>1</td><td>1</td></tr></table>"
        "<hr><h3>Is it free?</h3><p>Yes.</p><h3>Is it open?</h3><p>Yes.</p>"
        "<p>By J. Writer</p>"
        "<pre><code>total = add_up_the_values(values)\n\n"
        "total = add_up_the_values(values)</code></pre>"
        "</main></body></html>"
    )
    article = [paragraph, "* * *", table, "* * *", "Yes.", "Yes.", "By J. Writer", code]
    replay = [rewrapped, table, "Yes.", "Yes.", "By J. Writer"]

    assert html_article_text.drop_repeated_blocks(
        "\n\n".join(article + replay), html
    ) == "\n\n".join(article)


def test_an_identical_code_block_in_two_sections_survives():
    """A block the page shows twice keeps both copies; only trafilatura's
    wild-text replay (more copies than the page has) goes."""
    html = (
        "<html><body><main><h2>Setup</h2><p>Run this once:</p>" + CODE_HTML
        + "<h2>Usage</h2><p>Then again:</p>" + CODE_HTML + "</main></body></html>"
    )
    article = "\n\n".join(
        ["## Setup", "Run this once:", CODE_MD, "## Usage", "Then again:", CODE_MD]
    )
    # trafilatura 2.0's output for this page (under 250 characters): the
    # article, then its wild pass re-emitting every paragraph and code block.
    replay = "\n\n".join(["Run this once:", CODE_MD, "Then again:", CODE_MD])

    assert html_article_text.drop_repeated_blocks(article + "\n\n" + replay, html) == article
    assert html_article_text.drop_repeated_blocks(article, html) == article


@pytest.mark.parametrize(
    ("page", "repeated_line"),
    [
        (LONG_CODE_PAGE, "total = add_up_the_values(values)"),
        (LONG_CALLOUT_PAGE, CALLOUT),
        (LONG_TABLES_PAGE, "| 1 | 1 |"),
        (SHORT_CODE_PAGE, "total = add_up_the_values(values)"),
    ],
    ids=["long-code", "long-callout", "long-tables", "short-code"],
)
def test_a_block_the_page_repeats_keeps_both_copies(page, repeated_line):
    """Review N-1: a dedupe by text alone dropped a code block, callout or
    table that the page legitimately shows twice -- on long pages, which
    have no wild-text copies to remove. Through real trafilatura output.

    LOCAL EVIDENCE (skips in PR CI): the trafilatura extraction.
    """
    pytest.importorskip("trafilatura")

    article = html_article_text.extract_html_article(page)

    assert article.extractor == "trafilatura"
    assert article.content.count(repeated_line) == 2, article.content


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
        # The built-in reader drops the controls' own text (options, a
        # textarea's default). trafilatura's short-page baseline keeps it,
        # which is its own call.
        for control_text in FORM_CONTROL_TEXT:
            assert control_text not in content, (control_text, content)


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


@pytest.mark.parametrize(
    "page",
    [IMAGE_ONLY_MAIN_PAGE, IMAGE_ONLY_FIRST_ARTICLE_PAGE],
    ids=["image-only-main", "image-only-first-article"],
)
def test_an_empty_first_root_falls_back_to_the_pruned_page(extractor, tmp_path, page):
    """Re-review N-2: the whole-page safety net is for "pruning left
    nothing", not for "the first <main>/<article> is empty". Here the
    pruned page still holds the article, so no site chrome comes back."""
    source = tmp_path / "story.html"
    source.write_text(page, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    assert content.count(STORY_TEXT) == 1, content
    for chrome in SITE_CHROME:
        assert chrome not in content, (chrome, content)


def test_a_page_of_several_articles_keeps_every_article(extractor, tmp_path):
    """Task 3 review Minor 1 (Task 4 fix round 1): with no <main>, the
    built-in reader kept only the FIRST <article>, so the second post was
    gone while trafilatura kept both. A page of several top-level articles
    now reads from the pruned page: every article, no site chrome."""
    source = tmp_path / "journal.html"
    source.write_text(TWO_ARTICLES_WITH_CHROME_PAGE, encoding="utf-8")

    payload = parse_local_file_for_ingest(str(source), {})

    content = payload["content"]
    for post in (POST_ONE, POST_TWO):
        assert content.count(post) == 1, (post, content)
    for chrome in (*SITE_CHROME, "AsideRelatedPosts"):
        assert chrome not in content, (chrome, content)
    assert payload["metadata"]["html_extractor"] == extractor


def test_accordion_questions_in_buttons_are_kept(monkeypatch, tmp_path):
    """Re-review Minor 1: the built-in reader drops form controls' own text,
    never a <button>'s -- an ARIA accordion's questions are buttons. (Buttons
    in page chrome go with the chrome.) trafilatura drops every <button>
    itself, so this pins the built-in reader only; it runs in PR CI."""
    real = optional_deps.get_safe_import
    monkeypatch.setattr(
        optional_deps,
        "get_safe_import",
        lambda module_name, feature_name=None: (
            None if module_name == "trafilatura" else real(module_name, feature_name)
        ),
    )
    source = tmp_path / "faq.html"
    source.write_text(ACCORDION_PAGE, encoding="utf-8")

    payload = parse_local_file_for_ingest(str(source), {})

    assert payload["metadata"]["html_extractor"] == "fallback"
    for question in ACCORDION_QUESTIONS:
        assert payload["content"].count(question) == 1, (question, payload["content"])
    for chrome in SITE_CHROME:
        assert chrome not in payload["content"], (chrome, payload["content"])


def test_a_repeat_deep_in_the_article_never_reads_the_page(monkeypatch):
    """Round-2 re-review Minor 1: bound the dedupe's cost.

    trafilatura's wild-text pass only replays a main extraction shorter than
    its MIN_EXTRACTED_SIZE (250), which opens the output, so a repeat whose
    first copy starts later is legitimate and needs no page lookup. Counting
    every repeat scanned the whole page once per distinct block: 14 s at
    6.5 MB. Timing-free: the page parse raises if it is reached.
    """

    def page_parse_reached(html):
        raise AssertionError("a repeat outside the opening parsed the page")

    monkeypatch.setattr(html_article_text, "_visible_soup", page_parse_reached)
    markdown = "\n\n".join(
        [
            "# Guide",
            LEAD,
            "## Setup",
            "Run this once to set the total:",
            CODE_MD,
            "## Usage",
            "Run the same line again after each import:",
            CODE_MD,
        ]
    )

    assert html_article_text.drop_repeated_blocks(markdown, LONG_CODE_PAGE) == markdown


@pytest.mark.parametrize(
    ("page", "expected"),
    [
        (NO_TITLE_IMAGE_ONLY_MAIN_PAGE, "Story heading"),
        (NO_TITLE_TITLE_BLOCK_PAGE, "Notes on spaced repetition"),
    ],
    ids=["image-only-main", "page-level-title-block"],
)
def test_a_page_without_a_title_takes_its_h1(extractor, page, expected):
    """Round-2 re-review Minor 2: with no <title> or og:title, the title is
    the page's first h1 -- the article root's, else the document's (never
    an inline SVG's). It used to search only the pruned root, so an h1 in
    a page-level title block or beside an image-only <main> gave None."""
    assert html_article_text.extract_html_article(page).title == expected


def test_prose_that_starts_with_a_call_to_action_word_is_kept(extractor, tmp_path):
    """Final review I-1: the boilerplate line filter (dev's URL-only filter,
    now on every local ``.html`` import) dropped any paragraph opening with
    "Sign up", "Read more" or "Newsletter" -- whole ~100-character prose
    paragraphs, silently. Only a short standalone line is a call to action;
    "Sign up now" still goes. The ``fallback`` arm runs in PR CI."""
    source = tmp_path / "getting-started.html"
    source.write_text(PROSE_CTA_PAGE, encoding="utf-8")

    payload = parse_local_file_for_ingest(str(source), {})

    content = payload["content"]
    for paragraph in PROSE_STARTING_WITH_CTA_WORDS:
        assert content.count(paragraph) == 1, (paragraph, content)
    lines = [line.strip() for line in content.splitlines()]
    assert SHORT_CALL_TO_ACTION not in lines, content
    assert "Everything else is optional." in content
    assert payload["metadata"]["html_extractor"] == extractor


@pytest.mark.parametrize(
    ("line", "dropped"),
    [
        ("Sign up now", True),
        ("  Read more  ", True),
        ("Subscribe now to get each new issue the morning it comes out", True),
        ("Subscribe now to get each new issue the morning it comes out.", False),
        ("Newsletter issues from the last three years become searchable once "
         "the import of each issue has finished.", False),
    ],
    ids=["short", "short-padded", "60-chars", "61-chars", "paragraph"],
)
def test_the_boilerplate_filter_drops_only_short_standalone_lines(line, dropped):
    """Final review I-1, the bound: a matching line goes only when it is at
    most 60 characters after strip (calls to action are short)."""
    text = f"Kept heading\n\n{line}\n\nKept tail"

    assert (line.strip() not in html_article_text.strip_boilerplate(text)) is dropped


def test_a_section_header_keeps_its_heading(extractor, tmp_path):
    """Final review M1: a ``<header>``/``<footer>`` inside one of several
    sibling ``<section>``s belongs to that section, not the page; the
    built-in reader dropped both headings (and the section's footer).
    Page-level header and footer still go. The ``fallback`` arm is the PR-CI
    pin."""
    source = tmp_path / "study.html"
    source.write_text(SECTION_HEADER_PAGE, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    for paragraph in SECTION_TEXT:
        assert content.count(paragraph) == 1, (paragraph, content)
    for chrome in SITE_CHROME:
        assert chrome not in content, (chrome, content)
    if extractor == "fallback":
        for heading in ("## Part one: methods", "## Part two: results"):
            assert content.count(heading) == 1, (heading, content)
        assert "Table 2 holds the raw counts." in content, content
    # trafilatura 2.0 drops every heading of a page with no <main>/<article>
    # on its own -- with no prune_xpath at all, and for an <h2> outside any
    # <header> too (probe, 2026-12-03) -- and its own cleaning removes every
    # <footer>, so the headings are pinned on the built-in reader only.


def test_an_article_header_keeps_its_heading_once(extractor, tmp_path):
    """Final review M1, the controller's pin: the article's own header."""
    source = tmp_path / "story.html"
    source.write_text(ARTICLE_HEADER_STORY_PAGE, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    heading_lines = [line for line in content.splitlines() if "Story" in line]
    assert heading_lines == ["# Story"], content


@pytest.mark.parametrize(
    "placeholder",
    ["Untitled", "Untitled document", "Document", "Home", "index", "   ", "UNTITLED DOCUMENT"],
)
def test_a_placeholder_title_does_not_hide_the_h1(extractor, placeholder):
    """Final review M2: an editor's default ``<title>`` ("Untitled
    Document", Emmet's "Document") hid the page's real ``<h1>``: the import
    took the file stem, or stored "Document" as the title. A placeholder
    ``<title>`` or og:title now gives way to the first meaningful candidate,
    in the order ``<title>``, og:title, h1."""
    page = (
        f"<!doctype html><html><head><title>{placeholder}</title>"
        f'<meta property="og:title" content="{placeholder}"></head><body><main>'
        f"<h1>{HEADING}</h1><p>{BODY}</p></main></body></html>"
    )

    assert html_article_text.extract_html_article(page).title == HEADING


@pytest.mark.parametrize(
    ("page", "trafilatura_keeps_the_h1"),
    [
        (SECTION_WRAPPED_MAIN_PAGE, False),
        (SECTION_WRAPPED_PLAIN_PAGE, False),
        (SECTION_WRAPPED_LONG_MAIN_PAGE, True),
    ],
    ids=["with-main", "without-main", "with-main-long"],
)
def test_a_page_wrapping_section_does_not_exempt_the_site_chrome(
    extractor, tmp_path, page, trafilatura_keeps_the_h1
):
    """Final review round 2, N-1: the M1 fix let ANY ``<section>`` ancestor
    exempt a header/footer, so a theme that wraps the whole page in one
    ``<section>`` leaked its site header and footer (and trafilatura lost
    the ``<main>`` h1). Only a content division -- a section with a sibling
    section and no ``<main>``/``<article>`` inside -- keeps its own header
    and footer. The ``fallback`` arm is the PR-CI pin; the ``trafilatura``
    arm is LOCAL EVIDENCE."""
    source = tmp_path / "post.html"
    source.write_text(page, encoding="utf-8")

    content = parse_local_file_for_ingest(str(source), {})["content"]

    for chrome in WRAPPER_CHROME:
        assert chrome not in content, (chrome, content)
    assert content.count(WRAPPER_TEXT) == 1, content
    headings = [line for line in content.splitlines() if "Post title" in line]
    if extractor == "fallback" or trafilatura_keeps_the_h1:
        assert headings == ["# Post title"], content
    else:
        # trafilatura 2.0 drops this h1 on its own: on the short page with
        # the wrapper header pruned (its output is the same under the
        # ca4bfd7b9c prune), and on any page with no <main>/<article>.
        assert headings == [], content

