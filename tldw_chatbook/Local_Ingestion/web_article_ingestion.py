"""Fetch a URL and extract its article text for Library ingest.

Sync + dependency-light (httpx + trafilatura, no browser) so it runs inside
the spawn-based parse pool worker exactly like the file-parsing branches.
Heavy imports (httpx/trafilatura) are deferred inside the function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from .local_file_ingestion import PermanentIngestError, canonicalize_url

if TYPE_CHECKING:
    from ..Utils.egress import UrlProvenance

_MAX_BYTES = 10 * 1024 * 1024  # 10 MB body guard
_RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)


def extract_article_for_ingest(
    url: str,
    options: Dict[str, Any],
    *,
    url_provenance: Optional["UrlProvenance"] = None,
) -> Dict[str, Any]:
    """Fetch a URL and extract its readable article text for Library ingest.

    Runs synchronously inside the spawn parse-pool worker (``httpx`` and
    ``trafilatura`` are imported inside the function so the module scope stays
    stdlib-only). The response is streamed and aborted the moment it crosses
    the size cap -- an over-size or binary body is never fully buffered.
    ``html_article_text.extract_html_article`` extracts the main article text
    (tables kept, page chrome pruned), and the returned ``url`` is the
    canonicalized post-redirect URL.

    Args:
        url: The http(s) URL to fetch. Expected to be syntactically validated
            by the caller (the UI ``validate_url`` gate); a malformed or
            unsupported URL still fails permanently here.
        options: Ingest options. A ``title``/``author`` the user entered wins
            over the page's own.
        url_provenance: (TASK-20973) How this process came to hold ``url``.
            Only ``UrlProvenance.USER_ENTERED`` lets the URL vouch for its
            own (possibly private) origin; ``None`` means ``UNKNOWN`` and
            fails closed, so an agent-discovered research-source URL
            cannot reach an internal host.

    Returns:
        A ``result`` dict with keys ``content`` (boilerplate-stripped article
        text), ``title``, ``author``, ``keywords``, ``chunks``, ``analysis``,
        ``metadata`` (trafilatura extras plus ``ingestion_method``), and
        ``url`` (the canonical post-redirect URL) -- the shape consumed by the
        shared ingest tail in :func:`parse_local_file_for_ingest`.

    Raises:
        PermanentIngestError: For a failure that recurs identically on retry --
            an invalid/unsupported-protocol URL, a redirect loop, a DNS
            resolution failure, a non-408/429 4xx status, a non-HTML
            content-type, an over-size response, empty extraction, a URL
            blocked by the egress policy (SSRF guard), or a missing
            ``trafilatura`` dependency.
        httpx.HTTPError: For a retryable transport failure (network error,
            timeout, 5xx, or 408/429) -- propagated unwrapped so the parse
            worker classifies the job as retryable.
    """
    import httpx


    from tldw_chatbook.Utils.egress import (  # noqa: E402
        EgressBlockedError,
        EgressFetchError,
        MAX_FETCH_BYTES_PAGE,
        UrlProvenance,
        guarded_fetch_httpx,
        trusted_origins_for,
    )

    origins = trusted_origins_for(url, url_provenance or UrlProvenance.UNKNOWN)
    try:
        with httpx.Client(
            timeout=30.0,
            headers={"User-Agent": _UA, "Accept": "text/html,*/*"},
        ) as client:
            resp = guarded_fetch_httpx(
                url,
                client=client,
                max_bytes=min(_MAX_BYTES, MAX_FETCH_BYTES_PAGE),
                trusted_origins=origins,
            )
            try:
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status in _RETRYABLE_STATUS:
                    raise  # retryable
                raise PermanentIngestError(
                    f"URL fetch failed ({status}) for {url}"
                ) from exc
            ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if ctype and "html" not in ctype and "xml" not in ctype:
                raise PermanentIngestError(
                    f"URL is not a web page (content-type {ctype!r}): {url}"
                )
            final_url = resp.final_url
            body = resp.text
    except EgressBlockedError as exc:
        raise PermanentIngestError(
            f"URL blocked by egress policy (SSRF guard): {exc}"
        ) from exc
    except EgressFetchError as exc:
        raise PermanentIngestError(
            f"URL response too large or redirect chain invalid: {exc}"
        ) from exc
    except httpx.InvalidURL as exc:
        # Not an httpx.HTTPError subclass -- must be caught separately.
        raise PermanentIngestError(f"Invalid URL: {url}") from exc
    except httpx.HTTPError as exc:
        # network/timeout/5xx -> retryable; unsupported protocol, redirect
        # loop, or a DNS-resolution failure -> permanent (identical on retry).
        import socket

        if isinstance(exc, (httpx.UnsupportedProtocol, httpx.TooManyRedirects)):
            raise PermanentIngestError(
                f"URL could not be fetched ({type(exc).__name__}): {url}"
            ) from exc
        if isinstance(getattr(exc, "__cause__", None), socket.gaierror):
            raise PermanentIngestError(
                f"URL host could not be resolved: {url}"
            ) from exc
        raise  # retryable transport error

    from .document_titles import UNKNOWN_AUTHOR, entered, meaningful
    from .html_article_text import ArticleExtractorMissing, extract_html_article

    # TASK-34000.33 (L-21): the same extraction a local .html import uses --
    # page chrome pruned, tables kept (they were dropped), Markdown out.
    try:
        article = extract_html_article(body, url=str(final_url), allow_fallback=False)
    except ArticleExtractorMissing as exc:
        raise PermanentIngestError(
            "Web article ingest requires 'trafilatura' -- install with "
            "pip install tldw_chatbook[websearch]"
        ) from exc
    content = article.content
    if not content:
        raise PermanentIngestError(
            f"Couldn't extract article content -- the page may require JavaScript (not supported): {url}"
        )

    md = dict(article.metadata)
    md["ingestion_method"] = "web_article"

    return {
        "content": content,
        # TASK-34000.33 (L-20): what the user typed always wins; then the
        # page's own title (trafilatura's, site suffix removed, else
        # <title>/og:title/first h1); the URL last.
        "title": (
            entered(options.get("title"))
            or meaningful(article.page_title)
            or meaningful(article.title)
            or url
        ),
        "author": (
            entered(options.get("author"))
            or meaningful(article.author)
            or UNKNOWN_AUTHOR
        ),
        "keywords": [],
        "chunks": [],
        "analysis": "",
        "metadata": md,
        "url": canonicalize_url(final_url),
    }
