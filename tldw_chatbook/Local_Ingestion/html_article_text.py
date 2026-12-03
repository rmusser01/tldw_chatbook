"""One article-text extraction for local HTML files and fetched web pages.

TASK-34000.33 (L-21). A local ``.html`` import used to keep the WHOLE
document's text, one element per line: the ``<title>`` and the ``<h1>`` (the
heading twice), each table cell on its own line, and the site's navigation
and footer, which then surfaced in search answers and exports. URL imports
went through trafilatura but dropped tables. Both now call
:func:`extract_html_article`, so the same page reads the same either way.

trafilatura (the ``websearch`` extra) does the extraction when installed,
checked through ``optional_deps``. Without it, BeautifulSoup and markdownify
(both core dependencies) strip the same page chrome and keep each table row
on one line. Stdlib-only at import: the parsers load inside the call, which
runs in the parse worker.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

#: Elements that are never article text (dropped by both extractors).
_NEVER_TEXT_TAGS: tuple[str, ...] = (
    "head",
    "title",
    "script",
    "style",
    "noscript",
    "template",
    "form",
    "iframe",
    "nav",
    "aside",
)
#: Page chrome only at PAGE level: an article's own ``<header>`` holds its
#: heading and byline, and its own ``<footer>`` belongs to it.
_PAGE_LEVEL_TAGS: tuple[str, ...] = ("header", "footer")
_PRUNE_XPATHS: tuple[str, ...] = (
    "//nav",
    "//aside",
    "//header[not(ancestor::article or ancestor::main)]",
    "//footer[not(ancestor::article or ancestor::main)]",
)
#: trafilatura appends a second "wild text" pass to an article shorter than
#: its MIN_EXTRACTED_SIZE (250 characters): the review's page came back with
#: its paragraphs and table twice. A short page is still a page.
_MIN_EXTRACTED_SIZE = "1"
_BOILERPLATE = re.compile(
    r"^\s*(subscribe now|sign up|share on \w+|follow us|newsletter|read more|"
    r"thanks for reading|advertisement)\b.*$",
    re.IGNORECASE,
)


class ArticleExtractorMissing(RuntimeError):
    """trafilatura is not installed and the caller allowed no fallback."""


@dataclass(frozen=True)
class HtmlArticle:
    """One page's article text and what the page says about itself.

    Attributes:
        content: Markdown article text (headings, lists, ``| a | b |`` table
            rows), page chrome removed. ``""`` when nothing readable exists.
        title: ``<title>``, else ``og:title``, else the article's first
            ``<h1>``; ``None`` when the page has none.
        author: ``<meta name="author">``, else what trafilatura found.
        page_title: trafilatura's cleaned title (site suffix removed);
            ``None`` from the fallback.
        extractor: ``"trafilatura"`` or ``"fallback"``.
        metadata: trafilatura's sitename/hostname/language/date when known.
    """

    content: str
    title: str | None
    author: str | None
    page_title: str | None = None
    extractor: str = "fallback"
    metadata: dict[str, Any] = field(default_factory=dict)


def strip_boilerplate(text: str) -> str:
    """Drop newsletter/share/advert lines and collapse runs of blank lines."""
    lines = [line for line in text.splitlines() if not _BOILERPLATE.match(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_html_article(
    html: str, *, url: str | None = None, allow_fallback: bool = True
) -> HtmlArticle:
    """Extract one page's article text, title and author.

    Args:
        html: The decoded page.
        url: Where the page came from, for trafilatura's metadata only;
            ``None`` for a local file. It never changes the text.
        allow_fallback: ``False`` for URL imports, which keep requiring
            trafilatura (an install hint is the honest answer there) and
            report its empty output as such.

    Returns:
        The article; ``content`` is ``""`` when nothing readable was found.

    Raises:
        ArticleExtractorMissing: trafilatura is unavailable and
            ``allow_fallback`` is ``False``.
    """
    from bs4 import BeautifulSoup

    from ..Utils.optional_deps import get_safe_import

    soup = BeautifulSoup(html, "html.parser")
    head_title = _head_title(soup)
    author = _meta_content(soup, "name", "author")
    _drop_page_chrome(soup)
    root = soup.find("main") or soup.find("article") or soup.body or soup
    first_h1 = root.find("h1")
    title = head_title or _clean(first_h1.get_text(" ") if first_h1 else None)

    trafilatura = get_safe_import("trafilatura")
    if trafilatura is None and not allow_fallback:
        raise ArticleExtractorMissing("trafilatura is not installed")
    if trafilatura is not None:
        try:
            content, page_title, page_author, metadata = _trafilatura_article(
                trafilatura, html, url
            )
        except Exception:
            if not allow_fallback:
                raise
            content, page_title, page_author, metadata = "", None, None, {}
        if content or not allow_fallback:
            return HtmlArticle(
                content=content,
                title=title,
                author=author or page_author,
                page_title=page_title,
                extractor="trafilatura",
                metadata=metadata,
            )
    return HtmlArticle(
        content=_fallback_markdown(root),
        title=title,
        author=author,
        extractor="fallback",
    )


def _clean(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return " ".join(value.split()) or None


def _meta_content(soup: Any, attribute: str, value: str) -> str | None:
    tag = soup.find("meta", attrs={attribute: value})
    return _clean(tag.get("content") if tag is not None else None)


def _head_title(soup: Any) -> str | None:
    tag = soup.find("title")
    return _clean(tag.get_text(" ") if tag is not None else None) or _meta_content(
        soup, "property", "og:title"
    )


def _drop_page_chrome(soup: Any) -> None:
    """Remove, in place, what is never article text.

    ``decomposed`` guards a tag nested inside one removed earlier in the
    same pass: its attributes are already cleared.
    """
    for tag in soup.find_all(list(_NEVER_TEXT_TAGS)):
        if not tag.decomposed:
            tag.decompose()
    for tag in soup.find_all(list(_PAGE_LEVEL_TAGS)):
        if not tag.decomposed and tag.find_parent(["article", "main"]) is None:
            tag.decompose()


def _trafilatura_article(
    trafilatura: Any, html: str, url: str | None
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    from trafilatura.settings import use_config

    config = use_config()
    config.set("DEFAULT", "MIN_EXTRACTED_SIZE", _MIN_EXTRACTED_SIZE)
    content = trafilatura.extract(
        html,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        prune_xpath=list(_PRUNE_XPATHS),
        config=config,
    )
    meta = trafilatura.extract_metadata(html, default_url=url)
    metadata: dict[str, Any] = {}
    if meta is not None:
        metadata = {
            key: getattr(meta, key, None)
            for key in ("sitename", "hostname", "language", "date")
        }
    return (
        strip_boilerplate(content or ""),
        _clean(getattr(meta, "title", None)),
        _clean(getattr(meta, "author", None)),
        metadata,
    )


def _fallback_markdown(root: Any) -> str:
    """Markdown from the cleaned tree, one table row per line (core deps only)."""
    from markdownify import markdownify

    text = markdownify(
        str(root),
        heading_style="ATX",
        bullets="-",
        strip=["a", "img"],
        escape_asterisks=False,
        escape_underscores=False,
    )
    return strip_boilerplate(text)
