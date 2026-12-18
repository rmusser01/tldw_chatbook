# test_confluence_auth.py
#
# Unit tests for Confluence authentication
#
import os
from unittest.mock import Mock, patch

import pytest
import requests

# The Confluence package's __init__ imports its scraper, which imports
# playwright at module level, so even this requests-only module needs the
# [websearch] extra. CI's PR lanes install base + dev only: there the whole
# file errored at collection (#4196, 2026-12-15). The lanes that install
# [websearch] (test.yml, nightly-deep.yml) still run it.
pytest.importorskip("playwright", reason="the Confluence package imports playwright ([websearch] extra)")

from tldw_chatbook.Web_Scraping.Confluence.confluence_auth import (  # noqa: E402
    AuthMethod,
    ConfluenceAuth,
    create_confluence_auth,
)


class TestConfluenceAuth:
    """Test suite for Confluence authentication"""

    def test_init_confluence_auth(self):
        """Test ConfluenceAuth initialization"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        assert auth.base_url == "https://example.atlassian.net/wiki"
        assert auth.auth_method == AuthMethod.API_TOKEN
        assert not auth._auth_configured

    def test_configure_api_token(self):
        """Test API token configuration"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "test-api-token")

        assert auth._auth_configured
        assert auth.session.auth is not None
        assert auth.session.auth.username == "user@example.com"
        assert auth.session.auth.password == "test-api-token"

    def test_configure_api_token_missing_params(self):
        """Test API token configuration with missing parameters"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")

        with pytest.raises(ValueError, match="Username and API token are required"):
            auth.configure_api_token("", "token")

        with pytest.raises(ValueError, match="Username and API token are required"):
            auth.configure_api_token("user", "")

    def test_configure_basic_auth(self):
        """Test basic authentication configuration"""
        auth = ConfluenceAuth("https://example.com/confluence")
        auth.configure_basic_auth("testuser", "testpass")

        assert auth._auth_configured
        assert auth.session.auth is not None
        assert auth.session.auth.username == "testuser"
        assert auth.session.auth.password == "testpass"

    def test_configure_oauth(self):
        """Test OAuth configuration"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_oauth("test-oauth-token")

        assert auth._auth_configured
        assert auth.session.headers["Authorization"] == "Bearer test-oauth-token"

    def test_configure_oauth_missing_token(self):
        """Test OAuth configuration with missing token"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")

        with pytest.raises(ValueError, match="OAuth token is required"):
            auth.configure_oauth("")

    @patch("tldw_chatbook.Web_Scraping.Confluence.confluence_auth.get_cookies")
    def test_configure_cookies(self, mock_get_cookies):
        """Test cookie-based authentication"""
        mock_get_cookies.return_value = {
            "session_cookie": "test_value",
            "auth_cookie": "auth_value",
        }

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_cookies(browser="chrome")

        assert auth._auth_configured
        mock_get_cookies.assert_called_once_with(
            "example.atlassian.net", browser="chrome"
        )

    @patch("tldw_chatbook.Web_Scraping.Confluence.confluence_auth.get_cookies")
    def test_configure_cookies_no_cookies_found(self, mock_get_cookies):
        """Test cookie configuration when no cookies are found"""
        mock_get_cookies.return_value = {}

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")

        with pytest.raises(ValueError, match="No cookies found"):
            auth.configure_cookies(browser="chrome")

    def test_get_session_not_configured(self):
        """Test getting session when auth not configured"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")

        with pytest.raises(RuntimeError, match="Authentication not configured"):
            auth.get_session()

    def test_get_session_configured(self):
        """Test getting session when auth is configured"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")

        session = auth.get_session()
        assert session is not None
        assert isinstance(session, requests.Session)

    @patch(
        "tldw_chatbook.Web_Scraping.Confluence.confluence_auth.guarded_fetch_requests"
    )
    def test_test_authentication_success(self, mock_guarded_fetch):
        """Test successful authentication test

        TASK-589: the current-user probe must go through the egress-guarded
        fetch helper (SSRF protection), like every other Confluence request.
        """
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"displayName": "Test User"}
        mock_guarded_fetch.return_value = mock_response

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")

        result = auth.test_authentication()
        assert result is True
        mock_guarded_fetch.assert_called_once()

    @patch(
        "tldw_chatbook.Web_Scraping.Confluence.confluence_auth.guarded_fetch_requests"
    )
    def test_test_authentication_failure(self, mock_guarded_fetch):
        """Test failed authentication test"""
        mock_response = Mock()
        mock_response.status_code = 401
        mock_guarded_fetch.return_value = mock_response

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "wrong-token")

        result = auth.test_authentication()
        assert result is False

    @patch.object(requests.Session, "get")
    @patch(
        "tldw_chatbook.Web_Scraping.Confluence.confluence_auth.guarded_fetch_requests"
    )
    def test_test_authentication_routes_through_egress_guard(
        self, mock_guarded_fetch, mock_raw_get
    ):
        """TASK-589: no raw session.get bypass of the egress guard.

        ``test_authentication`` used to call ``self.session.get`` directly,
        bypassing SSRF protection (including the metadata hard-block) that
        every other request in this module goes through.
        """
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"displayName": "Test User"}
        mock_guarded_fetch.return_value = mock_response

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")

        assert auth.test_authentication() is True
        mock_raw_get.assert_not_called()
        mock_guarded_fetch.assert_called_once()
        call = mock_guarded_fetch.call_args
        fetched_url = call.args[0] if call.args else call.kwargs["url"]
        assert fetched_url.endswith("/rest/api/user/current")
        call_kwargs = call.kwargs
        assert call_kwargs["session"] is auth.get_session()
        assert call_kwargs["timeout"] == 10

    @patch(
        "tldw_chatbook.Web_Scraping.Confluence.confluence_auth.guarded_fetch_requests"
    )
    def test_test_authentication_blocked_by_egress_returns_false(
        self, mock_guarded_fetch
    ):
        """TASK-589: an egress-policy rejection fails the probe, fail-closed."""
        mock_guarded_fetch.side_effect = PermissionError("blocked by egress policy")

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")

        assert auth.test_authentication() is False

    def test_get_auth_headers_api_token(self):
        """Test getting auth headers for API token auth"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")

        headers = auth.get_auth_headers()
        assert "Authorization" in headers
        assert headers["Authorization"].startswith("Basic ")

    def test_get_auth_headers_oauth(self):
        """Test getting auth headers for OAuth"""
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_oauth("oauth-token")

        headers = auth.get_auth_headers()
        assert headers["Authorization"] == "Bearer oauth-token"

    @patch(
        "tldw_chatbook.Web_Scraping.Confluence.confluence_auth.guarded_fetch_requests"
    )
    def test_make_request(self, mock_guarded_fetch):
        """Test making authenticated request

        A plain GET with only headers/timeout kwargs routes through the
        egress-guarded fetch helper (SSRF protection), not
        ``requests.Session.request`` directly.
        """
        mock_response = Mock()
        mock_response.status_code = 200
        mock_guarded_fetch.return_value = mock_response

        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")

        response = auth.make_request("GET", "/rest/api/content/12345")

        assert response == mock_response
        mock_guarded_fetch.assert_called_once()
        call_args = mock_guarded_fetch.call_args
        assert (
            call_args[0][0]
            == "https://example.atlassian.net/wiki/rest/api/content/12345"
        )
        assert call_args.kwargs["trusted_origins"] == frozenset(
            {"example.atlassian.net"}
        )

    def test_create_confluence_auth_api_token(self):
        """Test factory function with API token config"""
        config = {
            "auth_method": "api_token",
            "username": "user@example.com",
            "api_token": "test-token",
        }

        auth = create_confluence_auth("https://example.atlassian.net/wiki", config)

        assert auth._auth_configured
        assert auth.auth_method == AuthMethod.API_TOKEN

    @patch.dict(
        os.environ,
        {"CONFLUENCE_USERNAME": "env_user", "CONFLUENCE_API_TOKEN": "env_token"},
    )
    def test_create_confluence_auth_from_env(self):
        """Test factory function using environment variables"""
        config = {"auth_method": "api_token"}

        auth = create_confluence_auth("https://example.atlassian.net/wiki", config)

        assert auth._auth_configured
        assert auth.session.auth.username == "env_user"
        assert auth.session.auth.password == "env_token"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestMakeRequestQueryConstruction:
    """`make_request` folds `params` into the URL so the guarded branch is
    reachable (all seven production call sites pass `params=`). Qodo review
    of #2800: that fold was hand-rolled string concatenation, which does not
    match what `requests` itself would have built.
    """

    @staticmethod
    def _auth():
        auth = ConfluenceAuth("https://example.atlassian.net/wiki")
        auth.configure_api_token("user@example.com", "token")
        return auth

    @patch(
        "tldw_chatbook.Web_Scraping.Confluence.confluence_auth.guarded_fetch_requests"
    )
    def _fetched_url(self, endpoint, params, mock_guarded_fetch):
        mock_guarded_fetch.return_value = Mock(status_code=200)
        self._auth().make_request("GET", endpoint, params=params)
        return mock_guarded_fetch.call_args[0][0]

    def test_the_query_precedes_a_fragment_instead_of_joining_it(self):
        """Appending after the whole URL put the query INSIDE the fragment,
        where it is never transmitted. Endpoints interpolate a server-supplied
        `page_id`, so this is reachable, not merely theoretical."""
        url = self._fetched_url("/rest/api/content/12#section", {"limit": 50})

        assert url == (
            "https://example.atlassian.net/wiki/rest/api/content/12"
            "?limit=50#section"
        )

    @pytest.mark.parametrize(
        "params",
        [
            {"cql": "type=page and space=DEV"},
            {"expand": ["body.storage", "version"]},
            {"start": 0, "limit": 25},
            {"spaceKey": "DEV", "type": "page", "limit": 100},
        ],
        ids=["string", "sequence", "ints", "mixed"],
    )
    def test_the_query_matches_what_requests_itself_would_build(self, params):
        """The documented contract is "arguments to pass to requests", so the
        built URL must equal the one `requests` prepares -- asserted against
        `requests` rather than against a hand-written expectation."""
        endpoint = "/rest/api/content"
        expected = requests.Request(
            "GET",
            f"https://example.atlassian.net/wiki{endpoint}",
            params=params,
        ).prepare().url

        assert self._fetched_url(endpoint, params) == expected

    def test_an_endpoint_that_already_has_a_query_keeps_both(self):
        url = self._fetched_url("/rest/api/content?expand=body", {"limit": 5})

        assert url == (
            "https://example.atlassian.net/wiki/rest/api/content"
            "?expand=body&limit=5"
        )


# TASK-34100.4.1: `api_token`, `password` and `oauth_token` match
# `is_sensitive_config_key`, so turning encryption on encrypts them. A value
# that is still `enc:` ciphertext must read as absent, so the environment
# variable is used (or the auth refuses), never the ciphertext. The package is
# not reachable from the app today; this keeps it safe if it is wired in.
_STRANDED = "enc:fake-stranded-ciphertext"


@pytest.mark.parametrize(
    ("auth_method", "config_key", "env_var"),
    [
        ("api_token", "api_token", "CONFLUENCE_API_TOKEN"),
        ("basic", "password", "CONFLUENCE_PASSWORD"),
        ("oauth", "oauth_token", "CONFLUENCE_OAUTH_TOKEN"),
    ],
)
def test_a_still_encrypted_secret_falls_back_to_its_env_var(
    monkeypatch, auth_method, config_key, env_var
):
    monkeypatch.setenv(env_var, "env-confluence-secret")
    monkeypatch.delenv("CONFLUENCE_USERNAME", raising=False)
    config = {"auth_method": auth_method, "username": "user", config_key: _STRANDED}

    auth = create_confluence_auth("https://example.atlassian.net/wiki", config)

    if auth_method == "oauth":
        assert auth.session.headers["Authorization"] == "Bearer env-confluence-secret"
    else:
        assert auth.session.auth.password == "env-confluence-secret"


@pytest.mark.parametrize(
    ("auth_method", "config_key", "env_var"),
    [
        ("api_token", "api_token", "CONFLUENCE_API_TOKEN"),
        ("basic", "password", "CONFLUENCE_PASSWORD"),
        ("oauth", "oauth_token", "CONFLUENCE_OAUTH_TOKEN"),
    ],
)
def test_a_still_encrypted_secret_without_env_refuses(
    monkeypatch, auth_method, config_key, env_var
):
    monkeypatch.delenv(env_var, raising=False)
    config = {"auth_method": auth_method, "username": "user", config_key: _STRANDED}

    with pytest.raises(ValueError):
        create_confluence_auth("https://example.atlassian.net/wiki", config)
