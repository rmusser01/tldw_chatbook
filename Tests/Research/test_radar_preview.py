"""Local preview has no storage or model dependency."""

from unittest.mock import Mock

import pytest

from tldw_chatbook.Research_Interop import academic_providers as providers
from tldw_chatbook.Research_Interop.local_research_search_service import (
    LocalResearchSearchService,
)


@pytest.mark.asyncio
async def test_preview_receipts(monkeypatch):
    paper = {"id": "1", "doi": "10.1234/x"}
    arxiv = Mock(return_value={"total_results": 2, "items": [paper]})
    oa = Mock(return_value={"total_results": 1, "items": [paper]})
    monkeypatch.setattr(providers, "search_arxiv", arxiv)
    monkeypatch.setattr(providers, "search_openalex", oa)
    policy = Mock()
    service = LocalResearchSearchService(policy_enforcer=policy)
    pages = await service.preview_academic(
        "long memory", providers=("arxiv", "openalex", "pubmed"), limit=1
    )
    policy.require_allowed.assert_called_once_with(
        action_id="research.search.providers.launch.local"
    )
    assert [(r.provider, r.status, r.count) for r in pages] == [
        ("arxiv", "truncated", 1),
        ("openalex", "complete", 1),
        ("pubmed", "unsupported", 0),
    ]
    assert [r.effective_query for r in pages[:2]] == [
        'all:"long memory"',
        "long memory",
    ]
    assert pages[0].items == pages[1].items == (paper,)
    oa.assert_called_once_with(
        query="long memory", results_per_page=1, require_total=True
    )
    arxiv.side_effect = RuntimeError("private")
    oa.return_value = {"total_results": 0, "items": []}
    pages = await service.preview_academic("memory")
    assert [p.status for p in pages] == ["failed", "complete"]
    assert "private" not in repr(pages)
    assert pages[1].count == 0


@pytest.mark.asyncio
async def test_preview_denied_or_invalid_never_fetches(monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(providers, "search_openalex", fetch)
    monkeypatch.setattr(providers, "search_arxiv", fetch)
    policy = Mock()
    service = LocalResearchSearchService(policy_enforcer=policy)
    for limit in (0, 101, True):
        with pytest.raises(ValueError):
            await service.preview_academic("memory", limit=limit)
    policy.require_allowed.side_effect = PermissionError
    with pytest.raises(PermissionError):
        await service.preview_academic("memory")
    fetch.assert_not_called()


@pytest.mark.asyncio
async def test_missing_counts_are_not_a_quiet_day(monkeypatch):
    from types import SimpleNamespace

    def response(*args, **kwargs):
        if "openalex" in args[2]:
            return SimpleNamespace(text='{"results":[]}')
        return SimpleNamespace(text='<feed xmlns="http://www.w3.org/2005/Atom"/>')

    monkeypatch.setattr(providers, "_request_with_retries", response)
    pages = await LocalResearchSearchService(policy_enforcer=Mock()).preview_academic(
        "sample"
    )
    assert [page.status for page in pages] == ["failed", "failed"]


@pytest.mark.asyncio
async def test_receipts_match_wire_queries_and_keep_both_provider_ids(monkeypatch):
    """Use real parsers and compare each receipt to its outgoing request."""
    from types import SimpleNamespace

    sent = {}

    def response(client, method, url, **kwargs):
        sent[url] = kwargs["params"]
        if url == providers.ARXIV_API_ENDPOINT:
            return SimpleNamespace(
                text="""<feed xmlns="http://www.w3.org/2005/Atom"
                xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
                <opensearch:totalResults>2</opensearch:totalResults>
                <entry><id>http://arxiv.org/abs/2401.00001v2</id><title>Memory</title></entry>
                </feed>"""
            )
        return SimpleNamespace(
            text='{"meta":{"count":1},"results":[{"id":"W1","doi":"https://doi.org/10.48550/arxiv.2401.00001"}]}'
        )

    monkeypatch.setattr(providers, "_request_with_retries", response)
    arxiv, openalex = await LocalResearchSearchService(
        policy_enforcer=Mock()
    ).preview_academic("long memory", limit=1)
    assert sent[providers.ARXIV_API_ENDPOINT]["search_query"] == arxiv.effective_query
    assert (
        sent[providers.OPENALEX_API_BASE + "/works"]["search"]
        == openalex.effective_query
    )
    assert (arxiv.status, openalex.status) == ("truncated", "complete")
    assert arxiv.items[0]["doi"] == openalex.items[0]["doi"]
    assert arxiv.items[0]["id"] != openalex.items[0]["id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"authorships": [{"author": {"display_name": ["private"]}}]},
        {"publication_year": ["private"]},
        {"is_retracted": "private"},
        {"abstract_inverted_index": ["private"]},
    ],
)
async def test_dated_metadata_rejects_lossy_adapter_coercion(monkeypatch, bad):
    import json
    from datetime import date
    from types import SimpleNamespace
    from tldw_chatbook.Research_Interop.radar import RadarProfile, preview_pages

    paper = {"id": "https://openalex.org/W1", **bad}
    response = SimpleNamespace(
        text=json.dumps({"meta": {"count": 1}, "results": [paper]})
    )
    monkeypatch.setattr(providers, "_request_with_retries", lambda *_a, **_kw: response)
    (page,) = await preview_pages(
        RadarProfile(query="q", providers=("openalex",)),
        date_window=(date(2026, 1, 1), date(2026, 1, 2)),
    )
    assert page.status == "failed" and "private" not in repr(page)


@pytest.mark.asyncio
async def test_dated_arxiv_rejects_wrong_offset(monkeypatch):
    from datetime import date
    from types import SimpleNamespace
    from tldw_chatbook.Research_Interop.radar import RadarProfile, preview_pages

    response = SimpleNamespace(
        text="""<feed xmlns="http://www.w3.org/2005/Atom"
    xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">
    <opensearch:totalResults>2</opensearch:totalResults>
    <opensearch:startIndex>0</opensearch:startIndex>
    <entry><id>https://arxiv.org/abs/2601.01234</id></entry></feed>"""
    )
    monkeypatch.setattr(providers, "_request_with_retries", lambda *_a, **_kw: response)
    (page,) = await preview_pages(
        RadarProfile(query="q", providers=("arxiv",), limit=1),
        date_window=(date(2026, 1, 1), date(2026, 1, 2)),
        page_number=2,
    )
    assert page.status == "failed"
