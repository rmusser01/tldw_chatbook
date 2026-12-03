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

from Tests.Local_Ingestion.test_web_article_ingestion import (
    _allow_public_dns,
    _client_returning,
    _handler_for,
)
from tldw_chatbook.DB.Client_Media_DB_v2 import MediaDatabase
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
