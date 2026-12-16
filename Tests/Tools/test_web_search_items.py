"""Tests for the structured web_search_items() seam in Tools/web_tool_impls.py."""

import pytest

from tldw_chatbook.Tools import web_tool_impls
from tldw_chatbook.Tools.web_tool_impls import (
    LocalToolError,
    SEARCH_CACHE_TTL_SECONDS,
    SEARCH_RESULT_MAX_BYTES,
    WebSearchItem,
    web_search,
    web_search_items,
)


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def search_env(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr(web_tool_impls, "time", clock)
    monkeypatch.setattr(web_tool_impls, "_saved_search_engine", lambda: None)
    web_tool_impls._reset_state_for_tests()
    yield clock
    web_tool_impls._reset_state_for_tests()


def _patch_search(monkeypatch, fn):
    monkeypatch.setattr(
        "tldw_chatbook.Web_Scraping.WebSearch_APIs.perform_websearch", fn
    )


def test_web_search_items_returns_structured_items_and_shares_cache_forward(
    search_env, monkeypatch
):
    calls = []
    payload = {
        "results": [
            {
                "title": "  Snippet Item  ",
                "url": " https://example.com/a ",
                "snippet": "  Primary snippet  ",
                "content": "Fallback content",
            },
            {
                "title": "  Content Item  ",
                "url": "https://example.com/b",
                "content": "  From content field  ",
            },
            {
                "title": None,
                "url": None,
                "content": None,
                "snippet": None,
            },
        ]
    }
    _patch_search(monkeypatch, lambda **kw: (calls.append(kw), payload)[1])

    backend_note, items = web_search_items("  Python   AsyncIO  ")
    assert backend_note == "Engine: duckduckgo (application default)"
    assert isinstance(items, tuple)
    assert items == (
        WebSearchItem(
            title="Snippet Item",
            url="https://example.com/a",
            snippet="Primary snippet",
        ),
        WebSearchItem(
            title="Content Item",
            url="https://example.com/b",
            snippet="From content field",
        ),
        WebSearchItem(
            title="No title",
            url="",
            snippet="No description available",
        ),
    )

    # Same normalized query in web_search() hits the shared cache.
    text = web_search("python asyncio")
    assert len(calls) == 1
    assert "1.   Snippet Item  " in text
    assert "Engine: duckduckgo (application default)" in text


def test_web_search_populates_cache_for_web_search_items(search_env, monkeypatch):
    calls = []
    payload = {
        "results": [
            {
                "title": "Result 1",
                "url": "https://example.com/1",
                "content": "Body 1",
            },
            {
                "title": "Result 2",
                "url": "https://example.com/2",
                "snippet": "Snippet 2",
            },
        ]
    }
    _patch_search(monkeypatch, lambda **kw: (calls.append(kw), payload)[1])

    text = web_search("  Shared   Query ")
    assert "Result 1" in text

    backend_note, items = web_search_items("shared query")
    assert len(calls) == 1
    assert backend_note == "Engine: duckduckgo (application default)"
    assert items == (
        WebSearchItem(
            title="Result 1",
            url="https://example.com/1",
            snippet="Body 1",
        ),
        WebSearchItem(
            title="Result 2",
            url="https://example.com/2",
            snippet="Snippet 2",
        ),
    )


def test_web_search_items_bounds_snippet_to_search_result_max_bytes(
    search_env, monkeypatch
):
    huge_snippet = "é" * (SEARCH_RESULT_MAX_BYTES + 100)
    _patch_search(
        monkeypatch,
        lambda **kw: {
            "results": [
                {
                    "title": "Large",
                    "url": "https://example.com/large",
                    "snippet": huge_snippet,
                }
            ]
        },
    )

    _, items = web_search_items("large snippet")
    assert len(items) == 1
    assert items[0].snippet.endswith("… [truncated]")
    prefix = items[0].snippet.removesuffix("… [truncated]")
    assert len(prefix.encode("utf-8")) <= SEARCH_RESULT_MAX_BYTES


def test_web_search_items_confirmed_empty_not_cached(search_env, monkeypatch):
    calls = []
    _patch_search(monkeypatch, lambda **kw: (calls.append(kw), {"results": []})[1])

    backend_note, items = web_search_items("no hits")
    assert backend_note == "Engine: duckduckgo (application default)"
    assert items == ()
    assert len(web_tool_impls._search_cache) == 0

    _, items_again = web_search_items("no hits")
    assert items_again == ()
    assert len(calls) == 2


@pytest.mark.parametrize("bad_query", ["", "   ", "\n\t", None, 123])
def test_web_search_items_invalid_query_raises(search_env, bad_query):
    with pytest.raises(
        LocalToolError, match=r"\[invalid-args\] query must be a non-empty string"
    ):
        web_search_items(bad_query)


@pytest.mark.parametrize(
    "response_or_exc,match",
    [
        (RuntimeError("provider down"), r"\[search-failed\].*provider down"),
        ({"error": "quota exceeded"}, r"\[search-failed\].*quota exceeded"),
        ("not a dict", r"unexpected response format"),
        ({"results": [{"title": 123}]}, r"unexpected response format"),
    ],
)
def test_web_search_items_failures_raise_with_provenance_and_are_not_cached(
    search_env, monkeypatch, response_or_exc, match
):
    calls = []

    def backend(**kw):
        calls.append(kw)
        if isinstance(response_or_exc, Exception):
            raise response_or_exc
        return response_or_exc

    _patch_search(monkeypatch, backend)

    with pytest.raises(LocalToolError, match=match) as exc_info:
        web_search_items("broken query", search_engine="bing")
    assert "Engine: bing (call override)" in str(exc_info.value)
    assert len(web_tool_impls._search_cache) == 0

    with pytest.raises(LocalToolError, match=match):
        web_search_items("broken query", search_engine="bing")
    assert len(calls) == 2


def test_web_search_items_handles_legacy_two_tuple_cache_entry(
    search_env, monkeypatch
):
    calls = []
    _patch_search(
        monkeypatch,
        lambda **kw: (
            calls.append(kw),
            {
                "results": [
                    {
                        "title": "Fresh",
                        "url": "https://example.com/fresh",
                        "snippet": "Fresh snippet",
                    }
                ]
            },
        )[1],
    )
    key = ("duckduckgo", "legacy query", web_tool_impls.SEARCH_DEFAULT_RESULT_COUNT)
    web_tool_impls._search_cache[key] = (
        search_env.monotonic() + SEARCH_CACHE_TTL_SECONDS,
        "1. Legacy\n   URL: https://example.com/legacy\n   Old",
    )

    # Legacy web_search() still hits the 2-tuple without calling the backend.
    legacy_text = web_search("legacy query")
    assert "Legacy" in legacy_text
    assert len(calls) == 0

    # web_search_items() gracefully falls through and refreshes cache to 3-tuple.
    backend_note, items = web_search_items("legacy query")
    assert len(calls) == 1
    assert backend_note == "Engine: duckduckgo (application default)"
    assert items == (
        WebSearchItem(
            title="Fresh",
            url="https://example.com/fresh",
            snippet="Fresh snippet",
        ),
    )
    assert len(web_tool_impls._search_cache[key]) == 3
