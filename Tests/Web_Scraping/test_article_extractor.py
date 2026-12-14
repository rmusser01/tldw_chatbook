"""
Unit tests for Article_Extractor_Lib.py

Tests core functionality including:
- URL validation
- Page title extraction
- Article scraping
- Error handling
- Security measures
"""

import pytest
import asyncio
from unittest.mock import Mock, patch, AsyncMock

# Import the module to test
import builtins

from tldw_chatbook.Web_Scraping.Article_Extractor_Lib import (
    get_page_title,
    scrape_article,
    scrape_and_no_summarize_then_ingest,
    ContentMetadataHandler,
    parse_csv_urls,
)


@pytest.fixture
def public_egress_dns(monkeypatch):
    """Answer the egress check's host lookups with one public address.

    TASK-45911: ``scrape_article`` runs ``check_url_or_raise_async`` before
    the mocked ``page.goto``, and that check resolves the host, which the
    network guard refuses. Under the per-test config redirect the check's
    config read failed closed first and a broad except swallowed it, so these
    tests never reached the lookup; on the bootstrap profile they do. A
    public address lets the check pass, so each test reaches the mocked page
    it is about.
    """
    from tldw_chatbook.Utils import egress

    def resolve(host):
        return ["93.184.216.34"]

    async def resolve_async(host):
        return resolve(host)

    monkeypatch.setattr(egress, "_resolve", resolve)
    monkeypatch.setattr(egress, "_resolve_async", resolve_async)


class TestParseCsvUrlsPandasGuard:
    """parse_csv_urls must degrade gracefully when pandas can't be imported."""

    def test_returns_empty_dict_when_find_spec_true_but_import_fails(
        self, monkeypatch, tmp_path
    ):
        """A broken/partial pandas install (find_spec succeeds, import raises)
        must return {} rather than propagating ImportError, matching the prior
        module-scope try/except behavior.

        Args:
            monkeypatch: pytest fixture used to force PANDAS_AVAILABLE and to
                make ``import pandas`` raise ImportError.
            tmp_path: pytest fixture; a real CSV path that is never read because
                the pandas import fails first.
        """
        import tldw_chatbook.Web_Scraping.Article_Extractor_Lib as mod

        # Simulate find_spec("pandas") having succeeded at import time.
        monkeypatch.setattr(mod, "PANDAS_AVAILABLE", True)

        real_import = builtins.__import__

        def _fail_pandas(name, *args, **kwargs):
            if name == "pandas" or name.startswith("pandas."):
                raise ImportError("simulated broken pandas install")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _fail_pandas)

        csv_path = tmp_path / "urls.csv"
        csv_path.write_text("url\nhttps://example.com\n", encoding="utf-8")

        assert parse_csv_urls(str(csv_path)) == {}

    def test_returns_empty_dict_when_pandas_unavailable(self, monkeypatch, tmp_path):
        """When PANDAS_AVAILABLE is False the function short-circuits to {}.

        Args:
            monkeypatch: pytest fixture used to force PANDAS_AVAILABLE False.
            tmp_path: pytest fixture; an unused CSV path.
        """
        import tldw_chatbook.Web_Scraping.Article_Extractor_Lib as mod

        monkeypatch.setattr(mod, "PANDAS_AVAILABLE", False)
        assert parse_csv_urls(str(tmp_path / "nope.csv")) == {}


class TestURLValidation:
    """Test URL validation in scraping functions."""

    @pytest.mark.asyncio
    async def test_scrape_article_invalid_url(self):
        """Test that invalid URLs are rejected."""
        invalid_urls = [
            "not-a-url",
            "javascript:alert('xss')",
            "file:///etc/passwd",
            "ftp://example.com",
            "",
            None,
            "http://",
            "https://",
        ]

        for url in invalid_urls:
            result = await scrape_article(url)
            assert result["extraction_successful"] is False
            assert "Invalid URL" in result["title"]

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("public_egress_dns")
    async def test_scrape_article_valid_url(self):
        """Test that valid URLs are accepted."""
        valid_urls = [
            "http://example.com",
            "https://example.com/article",
            "https://subdomain.example.com/path/to/article?param=value",
            "http://localhost:8000/test",
            "https://192.168.1.1/page",
        ]

        # Mock the config
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.load_and_log_configs"
        ) as mock_config:
            mock_config.return_value = {
                "web_scraper": {
                    "web_scraper_retry_count": 3,
                    "web_scraper_request_timeout": 60,
                    "web_scraper_stealth_mode": False,
                }
            }

            # Mock the actual scraping to avoid network calls
            with patch(
                "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.async_playwright"
            ) as mock_playwright:
                mock_browser = AsyncMock()
                mock_context = AsyncMock()
                mock_page = AsyncMock()

                mock_playwright.return_value.__aenter__.return_value.chromium.launch = (
                    AsyncMock(return_value=mock_browser)
                )
                mock_browser.new_context = AsyncMock(return_value=mock_context)
                mock_context.new_page = AsyncMock(return_value=mock_page)
                # page.goto returns Optional[Response]; None (a real Playwright
                # possibility for same-document nav) means "no redirect chain to
                # validate" -- keeps this mock decoupled from the egress
                # navigation-chain check, which has dedicated coverage elsewhere.
                mock_page.goto = AsyncMock(return_value=None)
                mock_page.content = AsyncMock(
                    return_value="<html><body>Test content</body></html>"
                )
                mock_page.wait_for_load_state = AsyncMock()

                for url in valid_urls:
                    result = await scrape_article(url)
                    # Should at least attempt to scrape valid URLs
                    assert "Invalid URL" not in result.get("title", "")


class TestPageTitleExtraction:
    """Test get_page_title function."""

    def test_get_page_title_success(self):
        """Test successful page title extraction."""
        # get_page_title now fetches through the egress guard, so patch that
        # seam rather than requests.get (which it no longer calls directly).
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.guarded_fetch_requests"
        ) as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.text = "<html><head><title>Test Title</title></head></html>"
            mock_get.return_value = mock_response

            title = get_page_title("https://example.com")
            assert title == "Test Title"

    def test_get_page_title_no_title_tag(self):
        """Test page without title tag."""
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.guarded_fetch_requests"
        ) as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.text = "<html><head></head></html>"
            mock_get.return_value = mock_response

            title = get_page_title("https://example.com")
            assert title == "Untitled"

    def test_get_page_title_invalid_url(self):
        """Test get_page_title with invalid URL."""
        title = get_page_title("not-a-valid-url")
        assert title == "Untitled"

    def test_get_page_title_network_error(self):
        """Test get_page_title with network error."""
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.guarded_fetch_requests"
        ) as mock_get:
            import requests

            mock_get.side_effect = requests.RequestException("Network error")

            title = get_page_title("https://example.com")
            assert title == "Untitled"


class TestSecurityMeasures:
    """Test security measures in the web scraping module."""

    def test_sql_like_pattern_escaping(self):
        """Test SQL LIKE pattern escaping."""
        # Import from cookie_cloner since that's where it's defined
        from tldw_chatbook.Web_Scraping.cookie_scraping.cookie_cloner import (
            escape_sql_like_pattern,
        )

        # Test normal domain
        assert escape_sql_like_pattern("example.com") == "example.com"

        # Test domains with special characters
        assert escape_sql_like_pattern("example%.com") == "example\\%.com"
        assert escape_sql_like_pattern("example_.com") == "example\\_.com"
        assert escape_sql_like_pattern("example\\test.com") == "example\\\\test.com"

        # Test SQL injection attempts
        assert (
            escape_sql_like_pattern("'; DROP TABLE cookies; --")
            == "'; DROP TABLE cookies; --"
        )
        assert escape_sql_like_pattern("%' OR '1'='1") == "\\%' OR '1'='1"

    def test_secure_temp_file_usage(self):
        """Test that temporary files are created securely."""
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.get_temp_manager"
        ) as mock_manager:
            mock_temp_manager = Mock()
            mock_temp_manager.create_temp_file.return_value = "/secure/temp/file.xml"
            mock_manager.return_value = mock_temp_manager

            # This would be called in generate_temp_sitemap_from_links
            # We're testing the pattern is followed
            from tldw_chatbook.Web_Scraping.Article_Extractor_Lib import (
                generate_temp_sitemap_from_links,
            )

            # Pass a set of links
            links = {"https://example.com/page1", "https://example.com/page2"}
            result = generate_temp_sitemap_from_links(links)

            # Check that temp file was created
            mock_temp_manager.create_temp_file.assert_called_once()
            assert result == "/secure/temp/file.xml"


class TestContentMetadataHandler:
    """Test ContentMetadataHandler class."""

    def test_metadata_handler_initialization(self):
        """Test ContentMetadataHandler initialization."""
        # ContentMetadataHandler is a static class with no instance attributes
        # Just verify it can be imported and has expected static methods
        assert hasattr(ContentMetadataHandler, "format_content_with_metadata")
        assert hasattr(ContentMetadataHandler, "extract_metadata")
        assert hasattr(ContentMetadataHandler, "has_metadata")
        assert hasattr(ContentMetadataHandler, "strip_metadata")


class TestErrorHandling:
    """Test error handling in scraping functions."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("public_egress_dns")
    async def test_scrape_article_timeout(self):
        """Test handling of timeout errors."""
        # Mock the config
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.load_and_log_configs"
        ) as mock_config:
            mock_config.return_value = {
                "web_scraper": {
                    "web_scraper_retry_count": 3,
                    "web_scraper_request_timeout": 60,
                    "web_scraper_stealth_mode": False,
                }
            }

            with patch(
                "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.async_playwright"
            ) as mock_playwright:
                mock_browser = AsyncMock()
                mock_context = AsyncMock()
                mock_page = AsyncMock()

                mock_playwright.return_value.__aenter__.return_value.chromium.launch = (
                    AsyncMock(return_value=mock_browser)
                )
                mock_browser.new_context = AsyncMock(return_value=mock_context)
                mock_context.new_page = AsyncMock(return_value=mock_page)

                # Simulate timeout
                mock_page.goto = AsyncMock(
                    side_effect=TimeoutError("Navigation timeout")
                )

                result = await scrape_article("https://example.com")
                assert result["extraction_successful"] is False

    def test_scrape_and_no_summarize_invalid_url(self):
        """Test scrape_and_no_summarize_then_ingest with invalid URL."""
        result = scrape_and_no_summarize_then_ingest(
            "invalid-url", ["test", "keywords"], "Test Title"
        )
        assert result == "Invalid URL provided."


class TestConcurrentOperations:
    """Test concurrent operation handling."""

    @pytest.mark.asyncio
    @pytest.mark.usefixtures("public_egress_dns")
    async def test_multiple_scrapes(self):
        """Test multiple concurrent scrapes."""
        urls = ["https://example1.com", "https://example2.com", "https://example3.com"]

        # Mock the config
        with patch(
            "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.load_and_log_configs"
        ) as mock_config:
            mock_config.return_value = {
                "web_scraper": {
                    "web_scraper_retry_count": 3,
                    "web_scraper_request_timeout": 60,
                    "web_scraper_stealth_mode": False,
                }
            }

            with patch(
                "tldw_chatbook.Web_Scraping.Article_Extractor_Lib.async_playwright"
            ) as mock_playwright:
                # Mock the browser operations
                mock_browser = AsyncMock()
                mock_context = AsyncMock()
                mock_page = AsyncMock()

                mock_playwright.return_value.__aenter__.return_value.chromium.launch = (
                    AsyncMock(return_value=mock_browser)
                )
                mock_browser.new_context = AsyncMock(return_value=mock_context)
                mock_context.new_page = AsyncMock(return_value=mock_page)
                # page.goto returns Optional[Response]; None (a real Playwright
                # possibility for same-document nav) means "no redirect chain to
                # validate" -- keeps this mock decoupled from the egress
                # navigation-chain check, which has dedicated coverage elsewhere.
                mock_page.goto = AsyncMock(return_value=None)
                mock_page.content = AsyncMock(
                    return_value="<html><body>Test</body></html>"
                )
                mock_page.wait_for_load_state = AsyncMock()

                # Run multiple scrapes concurrently
                tasks = [scrape_article(url) for url in urls]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                # Check that all completed without raising exceptions
                for result in results:
                    # Result should be a dict, not an exception
                    assert isinstance(result, dict)
                    assert not isinstance(result, Exception)


# --- task-32902 (tier-2 review, slice S14 P3) --------------------------------


def test_format_content_with_metadata_stamps_canonical_utc():
    """`ContentMetadataHandler` is duplicated: `Article_Scraper/utils.py` already
    stamps `utc_now_iso()`, this copy stamped a naive LOCAL
    `"%Y-%m-%d %H:%M:%S"`. It is on the live `scrape_article` path
    (`Article_Extractor_Lib.py:590`), not in the dead half of the module."""
    from tldw_chatbook.Utils.timestamps import parse_utc

    formatted = ContentMetadataHandler.format_content_with_metadata(
        url="https://example.com/a", content="body text"
    )
    metadata, _clean = ContentMetadataHandler.extract_metadata(formatted)
    stamp = metadata["ingestion_date"]
    assert stamp.endswith("Z"), stamp
    assert parse_utc(stamp).tzinfo is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
