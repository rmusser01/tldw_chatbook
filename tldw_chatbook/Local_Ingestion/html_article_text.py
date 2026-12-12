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
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

#: What is never visible text: the last-resort pass removes only these.
_NEVER_VISIBLE_TAGS: tuple[str, ...] = (
    "head",
    "title",
    "script",
    "style",
    "noscript",
    "template",
)
#: Elements that are never article text (dropped by the built-in reader).
_NEVER_TEXT_TAGS: tuple[str, ...] = _NEVER_VISIBLE_TAGS + ("iframe", "nav", "aside")
#: A ``<form>`` is unwrapped, not dropped: ASP.NET WebForms wraps the whole
#: page in one. Only the controls' own text goes (options, a textarea's
#: default). A ``<button>`` stays: an ARIA accordion's questions are
#: buttons, and buttons in page chrome go with the chrome.
_FORM_CONTROL_TAGS: tuple[str, ...] = (
    "input",
    "select",
    "textarea",
    "option",
    "datalist",
)
#: Page chrome only at PAGE level: an article's own ``<header>`` holds its
#: heading and byline, and its own ``<footer>`` belongs to it; so do a
#: content division's -- a ``<section>`` with a sibling ``<section>`` and no
#: ``<main>``/``<article>`` inside (TASK-34000.33 final review M1). A lone
#: section, or one holding the main content, may be a theme's page wrapper
#: around the site header and footer, so it exempts nothing (round 2,
#: N-1). ``nav`` and ``aside`` go wherever they are.
_PAGE_LEVEL_TAGS: tuple[str, ...] = ("header", "footer")
_CONTENT_ANCESTORS: tuple[str, ...] = ("article", "main")
_INSIDE_OWNED_SCOPE = (
    "ancestor::article or ancestor::main or "
    "ancestor::section[not(.//main or .//article)]"
    "[preceding-sibling::section or following-sibling::section]"
)
_PRUNE_XPATHS: tuple[str, ...] = (
    "//nav",
    "//aside",
    *(f"//{tag}[not({_INSIDE_OWNED_SCOPE})]" for tag in _PAGE_LEVEL_TAGS),
)
#: Whitespace and Markdown markup, stripped from a block AND from the page's
#: visible text before they are compared (``drop_repeated_blocks``).
_KEY_MARKUP = re.compile(r"[\s*_`|#>\-]")
#: trafilatura's default MIN_EXTRACTED_SIZE: its wild-text pass replays only
#: a main extraction shorter than this, which opens the output, so only a
#: repeat whose first copy starts within this many key characters can be a
#: replay. A higher minimum would only keep a duplicate, never drop text.
_WILD_PASS_OPENING_CHARS = 250
_FENCE = re.compile(r"^\s*(```|~~~)")
_BOILERPLATE = re.compile(
    r"^\s*(subscribe now|sign up|share on \w+|follow us|newsletter|read more|"
    r"thanks for reading|advertisement)\b.*$",
    re.IGNORECASE,
)
#: Calls to action are short. A longer line that merely starts with one of
#: those words is a prose paragraph ("Sign up for an account first, then
#: ..."), and both extractors emit a paragraph as one line, so the filter
#: dropped whole paragraphs (TASK-34000.33 final review I-1).
_BOILERPLATE_MAX_CHARS = 60


class ArticleExtractorMissing(RuntimeError):
    """trafilatura is not installed and the caller allowed no fallback."""


@dataclass(frozen=True)
class HtmlArticle:
    """One page's article text and what the page says about itself.

    Attributes:
        content: Markdown article text (headings, lists, ``| a | b |`` table
            rows), page chrome removed. ``""`` when nothing readable exists.
        title: The first meaningful one of ``<title>``, ``og:title``, the
            article's first ``<h1>`` and the document's (a page-level title
            block); a placeholder ("Untitled Document", "Document") or a
            bare file name gives way to the next (``document_titles.
            meaningful``). ``None`` when the page has none worth using.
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
    """Drop short newsletter/share/advert lines; collapse runs of blank lines.

    A line goes only when it matches the call-to-action pattern AND is at
    most ``_BOILERPLATE_MAX_CHARS`` characters after strip; a longer line is
    prose and is kept.
    """
    lines = [line for line in text.splitlines() if not _is_call_to_action(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _is_call_to_action(line: str) -> bool:
    return len(line.strip()) <= _BOILERPLATE_MAX_CHARS and bool(_BOILERPLATE.match(line))


def drop_repeated_blocks(text: str, html: str) -> str:
    """Keep no more copies of a Markdown block than the page itself shows.

    trafilatura re-appends a short article's paragraphs, code and tables in a
    second "wild text" pass (below its MIN_EXTRACTED_SIZE, 250 characters).
    That minimum stays at the default because the same pass recovers
    ``<div>`` text and a second ``<article>``. A copy the pass adds is one
    more than the page's own visible text holds; a block the page really
    repeats (a code block in two sections, a "Yes." answer) exists that many
    times in the source. So each repeated block keeps at most as many copies
    as the page shows, earliest first. Every doubt keeps text: a block whose
    text cannot be found on the page keeps all its copies, and a substring
    match can only raise the count. Only a repeat whose first copy starts
    within the output's opening ``_WILD_PASS_OPENING_CHARS`` key characters
    is checked (every replayed original sits there); the rest are kept
    without parsing the page, which keeps the cost linear in its size.

    Blocks are separated by blank lines; a fenced code block is one block,
    so rows of one table and lines of one code block are never compared. A
    block of markup alone (``* * *``) is never dropped.

    Args:
        text: Markdown from trafilatura.
        html: The page it came from.

    Returns:
        ``text`` itself when no block repeats; otherwise the kept blocks,
        joined by one blank line.
    """
    blocks = _markdown_blocks(text)
    keys = [_block_key(block) for block in blocks]
    # Only a repeat whose first copy opens the output can be a replay; the
    # bound keeps the page lookup to a few keys (one scan per key).
    first_at: dict[str, int] = {}
    position = 0
    for key in keys:
        first_at.setdefault(key, position)
        position += len(key)
    repeated = {
        key
        for key, count in Counter(keys).items()
        if key and count > 1 and first_at[key] < _WILD_PASS_OPENING_CHARS
    }
    if not repeated:
        return text
    page = _block_key(_visible_soup(html).get_text(""))
    allowed = {key: page.count(key) for key in repeated}
    used: Counter[str] = Counter()
    kept: list[str] = []
    for block, key in zip(blocks, keys):
        if key in repeated:
            if allowed[key] and used[key] >= allowed[key]:
                continue
            used[key] += 1
        kept.append(block)
    return "\n\n".join(kept)


def _markdown_blocks(text: str) -> list[str]:
    """Split Markdown on blank lines, keeping a fenced code block whole."""
    blocks: list[list[str]] = [[]]
    in_fence = False
    for line in text.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        if not line.strip() and not in_fence:
            if blocks[-1]:
                blocks.append([])
            continue
        blocks[-1].append(line)
    return ["\n".join(lines) for lines in blocks if lines]


def _block_key(text: str) -> str:
    """Text compared across Markdown and HTML: NFC, no whitespace or markup."""
    return _KEY_MARKUP.sub("", unicodedata.normalize("NFC", text))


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
        The article; ``content`` is ``""`` only when the page has no visible
        text at all (the built-in reader falls back to the page's whole
        visible text when pruning its chrome leaves nothing).

    Raises:
        ArticleExtractorMissing: trafilatura is unavailable and
            ``allow_fallback`` is ``False``.
    """
    from ..Utils.optional_deps import get_safe_import

    trafilatura = get_safe_import("trafilatura")
    if trafilatura is None and not allow_fallback:
        raise ArticleExtractorMissing("trafilatura is not installed")

    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    # The head is pruned with the chrome, so its candidates are read first.
    head_titles = (_title_tag_text(soup), _meta_content(soup, "property", "og:title"))
    author = _meta_content(soup, "name", "author")
    # Before pruning: an h1 in a page-level title block, or beside an
    # image-only <main>, is still the page's h1.
    document_h1 = _first_h1_text(soup)
    _drop_page_chrome(soup)
    body = soup.body or soup
    root = _article_root(soup) or body
    title = _first_meaningful_title((*head_titles, _first_h1_text(root), document_h1))

    if trafilatura is not None:
        try:
            content, page_title, page_author, metadata = _trafilatura_article(
                trafilatura, html, url
            )
        except Exception as exc:
            if not allow_fallback:
                raise
            from loguru import logger

            logger.debug(
                f"trafilatura failed ({type(exc).__name__}); using the built-in reader"
            )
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
    # An empty <main> or lone <article> (an image-only hero) falls back to
    # the pruned page; only when pruning truly left nothing
    # does the page's whole visible text come back (chrome included).
    content = _fallback_markdown(root)
    if not content and root is not body:
        content = _fallback_markdown(body)
    return HtmlArticle(
        content=content or _visible_markdown(html),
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


def _page_title_tag(soup: Any) -> Any:
    """The document's own ``<title>``: the head's first, never an SVG's.

    An inline ``<svg>`` carries ``<title>`` as its icon label ("Menu"); a
    page with no head ``<title>`` used to take that as its title.
    """
    for scope in (soup.head, soup):
        if scope is None:
            continue
        for tag in scope.find_all("title"):
            if tag.find_parent("svg") is None:
                return tag
    return None


def _first_h1_text(scope: Any) -> str | None:
    """The first ``<h1>`` in ``scope`` that has text, never an inline SVG's."""
    for tag in scope.find_all("h1"):
        if tag.find_parent("svg") is None and (text := _clean(tag.get_text(" "))):
            return text
    return None


def _title_tag_text(soup: Any) -> str | None:
    tag = _page_title_tag(soup)
    return _clean(tag.get_text(" ") if tag is not None else None)


def _first_meaningful_title(candidates: tuple[str | None, ...]) -> str | None:
    """The first candidate that is a real title, not an editor's default.

    The import's own junk-title rule (``document_titles.meaningful``):
    a ``<title>`` of "Untitled Document" or Emmet's "Document" used to hide
    the page's ``<h1>`` (TASK-34000.33 final review M2).
    """
    from .document_titles import meaningful

    for candidate in candidates:
        text = meaningful(candidate)
        if text is not None:
            return text
    return None


def _article_root(soup: Any) -> Any:
    """The one element holding the article in a chrome-pruned page.

    The first ``<main>``; else the page's only top-level ``<article>`` (one
    with no ``<article>`` around it -- comments nested in a post do not
    count). ``None`` for a page of several articles, so the reader takes the
    pruned page and keeps every one: it used to keep only the first.
    """
    main = soup.find("main")
    if main is not None:
        return main
    articles = [
        article
        for article in soup.find_all("article")
        if article.find_parent("article") is None
    ]
    return articles[0] if len(articles) == 1 else None


def _drop_page_chrome(soup: Any) -> None:
    """Remove, in place, what is never article text.

    ``decomposed`` guards a tag nested inside one removed earlier in the
    same pass: its attributes are already cleared.
    """
    for tag in soup.find_all(list(_NEVER_TEXT_TAGS + _FORM_CONTROL_TAGS)):
        if not tag.decomposed:
            tag.decompose()
    for form in soup.find_all("form"):
        form.unwrap()
    for tag in soup.find_all(list(_PAGE_LEVEL_TAGS)):
        if not tag.decomposed and not _inside_owned_scope(tag):
            tag.decompose()


def _inside_owned_scope(tag: Any) -> bool:
    """``_INSIDE_OWNED_SCOPE`` for BeautifulSoup: the header or footer
    belongs to an article, the main content, or a content-division section."""
    if tag.find_parent(list(_CONTENT_ANCESTORS)) is not None:
        return True
    return any(
        section.find(list(_CONTENT_ANCESTORS)) is None
        and (
            section.find_previous_sibling("section") is not None
            or section.find_next_sibling("section") is not None
        )
        for section in tag.find_parents("section")
    )


def _trafilatura_article(
    trafilatura: Any, html: str, url: str | None
) -> tuple[str, str | None, str | None, dict[str, Any]]:
    content = trafilatura.extract(
        html,
        output_format="markdown",
        include_comments=False,
        include_tables=True,
        prune_xpath=list(_PRUNE_XPATHS),
    )
    meta = trafilatura.extract_metadata(html, default_url=url)
    metadata: dict[str, Any] = {}
    if meta is not None:
        metadata = {
            key: getattr(meta, key, None)
            for key in ("sitename", "hostname", "language", "date")
        }
    return (
        drop_repeated_blocks(strip_boilerplate(content or ""), html),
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


def _visible_soup(html: str) -> Any:
    """A fresh parse with only what is never visible removed."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(list(_NEVER_VISIBLE_TAGS)):
        if not tag.decomposed:
            tag.decompose()
    return soup


def _visible_markdown(html: str) -> str:
    """The page's whole visible text, for when pruning its chrome left nothing.

    A page whose only text sits in what reads as chrome (a page-level
    ``<header>``, say) still imports what dev stored; only what is never
    visible (head, scripts, styles, templates) is removed. Runs only on that
    rare path, so the second parse costs nothing otherwise.
    """
    soup = _visible_soup(html)
    return _fallback_markdown(soup.body or soup)
