from datetime import datetime, timezone
from unittest.mock import AsyncMock
import httpx
import pytest
from tldw_chatbook.Subscriptions.scrapers import hackernews_scraper as hn
from tldw_chatbook.Subscriptions.web_scraping_pipelines import (
    ScrapingConfig,
    ScrapingPipelineFactory,
)

RSS = """<rss><channel><item><title>Local story</title><link>https://example.test/report</link>
<comments>https://news.ycombinator.com/item?id=42</comments>
<pubDate>Wed, 02 Dec 2026 12:00:00 +0000</pubDate>
<description>Points: 7 Comments: 2</description></item></channel></rss>"""


@pytest.mark.asyncio
@pytest.mark.bootstrap_profile
@pytest.mark.parametrize("failure", [False, True])
async def test_registered_enrichment_preserves_dated_external_story(
    monkeypatch, failure
):
    pipeline = ScrapingPipelineFactory.create_pipeline(
        ScrapingConfig(
            url="https://news.ycombinator.com/rss",
            pipeline_type="hn",
            options={"include_comments": True},
        )
    )
    monkeypatch.setattr(pipeline, "_fetch_rss_feed", AsyncMock(return_value=RSS))
    children = [{"text": "Recorded discussion"}]
    fetch = AsyncMock(
        side_effect=httpx.ConnectError("offline") if failure else None,
        return_value=httpx.Response(200, json={"children": children}),
    )
    monkeypatch.setattr(hn, "guarded_fetch_httpx_async", fetch)
    (row,) = await pipeline.scrape()
    assert fetch.await_count == 1
    assert fetch.await_args.args == (f"{pipeline.HN_ALGOLIA_API}/items/42",)
    assert row.url == "https://example.test/report"
    assert row.published_date == datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    assert row.title == "Local story" and row.metadata["points"] == 7
    assert row.metadata.get("comments_data", []) == ([] if failure else children)
