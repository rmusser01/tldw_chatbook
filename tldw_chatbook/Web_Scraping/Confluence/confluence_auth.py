# confluence_auth.py
#
# Handles authentication for Confluence API access
#
# Imports
import os
import base64
from typing import Dict, Optional, Any
from enum import Enum
import requests
from requests.models import PreparedRequest
import threading

from requests.auth import HTTPBasicAuth

#
# Third-party imports
from loguru import logger

#
# Local imports
from ..cookie_scraping.cookie_cloner import get_cookies
from ...Utils.egress import (
    MAX_FETCH_BYTES_PAGE,
    check_url_or_raise,
    guarded_fetch_requests,
    origin_set,
    read_bounded_requests_response,
)
from ...Utils.tls_trust import requests_verify
#
#######################################################################################################################
#
# Classes and Functions


class AuthMethod(Enum):
    """Supported authentication methods for Confluence"""

    API_TOKEN = "api_token"
    OAUTH = "oauth"
    COOKIES = "cookies"
    BASIC = "basic"


class ConfluenceAuth:
    """Handles authentication for Confluence API requests"""

    def __init__(self, base_url: str, auth_method: AuthMethod = AuthMethod.API_TOKEN):
        """
        Initialize Confluence authentication

        Args:
            base_url: The base URL of the Confluence instance (e.g., https://example.atlassian.net/wiki)
            auth_method: The authentication method to use
        """
        self.base_url = base_url.rstrip("/")
        self.auth_method = auth_method
        self.session = requests.Session()
        self.session.verify = requests_verify()
        self._auth_configured = False
        #: Serializes use of the shared `requests.Session` (task-585 review).
        #:
        #: `requests.Session` is not thread-safe -- cookies, connection pool
        #: and headers are mutable and unsynchronized. That was harmless while
        #: every call ran inline on the event loop: `scrape_many`'s
        #: `asyncio.gather` looked concurrent but each blocking `make_request`
        #: serialized the others anyway. Moving those calls to
        #: `asyncio.to_thread` made the concurrency real, so N worker threads
        #: could touch one session at once.
        #:
        #: A lock rather than a thread-local session: `self.session` also
        #: carries the AUTH configuration (`configure_api_token` and friends
        #: set `.auth`/`.headers`/`.cookies` on it), so per-thread copies would
        #: silently stop inheriting any configuration applied after the thread
        #: made its first call. Serialized-but-off-loop still delivers what the
        #: offload was for: the UI no longer freezes for the request duration.
        self._session_lock = threading.Lock()

    def configure_api_token(self, username: str, api_token: str) -> None:
        """
        Configure API token authentication (recommended for Atlassian Cloud)

        Args:
            username: User's email address
            api_token: API token generated from Atlassian account settings
        """
        if not username or not api_token:
            raise ValueError(
                "Username and API token are required for API token authentication"
            )

        # For Atlassian Cloud, use Basic Auth with email and API token
        self.session.auth = HTTPBasicAuth(username, api_token)
        self._auth_configured = True
        logger.info(f"Configured API token authentication for user: {username}")

    def configure_basic_auth(self, username: str, password: str) -> None:
        """
        Configure basic authentication (for self-hosted Confluence)

        Args:
            username: Username
            password: Password
        """
        if not username or not password:
            raise ValueError(
                "Username and password are required for basic authentication"
            )

        self.session.auth = HTTPBasicAuth(username, password)
        self._auth_configured = True
        logger.info(f"Configured basic authentication for user: {username}")

    def configure_oauth(
        self, oauth_token: str, oauth_token_secret: Optional[str] = None
    ) -> None:
        """
        Configure OAuth authentication

        Args:
            oauth_token: OAuth access token
            oauth_token_secret: OAuth token secret (for OAuth 1.0)
        """
        if not oauth_token:
            raise ValueError("OAuth token is required for OAuth authentication")

        # For OAuth 2.0 (Bearer token)
        self.session.headers.update({"Authorization": f"Bearer {oauth_token}"})
        self._auth_configured = True
        logger.info("Configured OAuth authentication")

    def configure_cookies(self, browser: str = "all") -> None:
        """
        Configure cookie-based authentication by extracting cookies from browser

        Args:
            browser: Browser to extract cookies from ('chrome', 'firefox', 'edge', 'safari', or 'all')
        """
        # Extract domain from base URL
        from urllib.parse import urlparse

        domain = urlparse(self.base_url).netloc

        # Get cookies from browser
        cookies = get_cookies(domain, browser=browser)

        if not cookies:
            raise ValueError(
                f"No cookies found for domain {domain} in browser {browser}"
            )

        # Convert cookies to requests-compatible format
        for name, value in cookies.items():
            self.session.cookies.set(name, value, domain=domain)

        self._auth_configured = True
        logger.info(
            f"Configured cookie authentication with {len(cookies)} cookies from {browser}"
        )

    def configure_from_env(self) -> None:
        """Configure authentication from environment variables"""
        auth_method = os.getenv("CONFLUENCE_AUTH_METHOD", "api_token").lower()

        if auth_method == "api_token":
            username = os.getenv("CONFLUENCE_USERNAME")
            api_token = os.getenv("CONFLUENCE_API_TOKEN")
            if username and api_token:
                self.configure_api_token(username, api_token)
                logger.info("Configured authentication from environment variables")
            else:
                raise ValueError(
                    "CONFLUENCE_USERNAME and CONFLUENCE_API_TOKEN environment variables required"
                )

        elif auth_method == "basic":
            username = os.getenv("CONFLUENCE_USERNAME")
            password = os.getenv("CONFLUENCE_PASSWORD")
            if username and password:
                self.configure_basic_auth(username, password)
                logger.info("Configured basic auth from environment variables")
            else:
                raise ValueError(
                    "CONFLUENCE_USERNAME and CONFLUENCE_PASSWORD environment variables required"
                )

        elif auth_method == "oauth":
            oauth_token = os.getenv("CONFLUENCE_OAUTH_TOKEN")
            if oauth_token:
                self.configure_oauth(oauth_token)
                logger.info("Configured OAuth from environment variables")
            else:
                raise ValueError("CONFLUENCE_OAUTH_TOKEN environment variable required")

        elif auth_method == "cookies":
            browser = os.getenv("CONFLUENCE_BROWSER", "all")
            self.configure_cookies(browser)

        else:
            raise ValueError(f"Unsupported auth method from environment: {auth_method}")

    def get_session(self) -> requests.Session:
        """
        Get the configured requests session

        Returns:
            Configured requests.Session object
        """
        if not self._auth_configured:
            raise RuntimeError(
                "Authentication not configured. Call one of the configure_* methods first."
            )

        return self.session

    def test_authentication(self) -> bool:
        """
        Test if authentication is working by making a simple API call

        Returns:
            True if authentication is successful, False otherwise
        """
        try:
            # Try to get current user info. TASK-589: routes through the
            # egress guard like every other request in this module -- a raw
            # session.get here bypassed SSRF protection (including the
            # metadata hard-block) on a caller-named base_url.
            response = guarded_fetch_requests(
                f"{self.base_url}/rest/api/user/current",
                session=self.session,
                max_bytes=MAX_FETCH_BYTES_PAGE,
                trusted_origins=origin_set(self.base_url),
                timeout=10,
                headers={"Accept": "application/json"},
            )

            if response.status_code == 200:
                user_data = response.json()
                logger.info(
                    f"Authentication successful. Logged in as: {user_data.get('displayName', 'Unknown')}"
                )
                return True
            else:
                logger.error(
                    f"Authentication failed with status code: {response.status_code}"
                )
                return False

        except Exception as e:
            logger.error(f"Authentication test failed: {str(e)}")
            return False

    def get_auth_headers(self) -> Dict[str, str]:
        """
        Get authentication headers for manual requests

        Returns:
            Dictionary of authentication headers
        """
        if not self._auth_configured:
            raise RuntimeError("Authentication not configured")

        headers = dict(self.session.headers)

        # Add basic auth header if using HTTPBasicAuth
        if self.session.auth and isinstance(self.session.auth, HTTPBasicAuth):
            credentials = f"{self.session.auth.username}:{self.session.auth.password}"
            encoded = base64.b64encode(credentials.encode()).decode()
            headers["Authorization"] = f"Basic {encoded}"

        return headers

    def make_request(self, method: str, endpoint: str, **kwargs) -> requests.Response:
        """
        Make an authenticated request to Confluence API

        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint (relative to base URL)
            **kwargs: Additional arguments to pass to requests

        Returns:
            Response object
        """
        if not self._auth_configured:
            raise RuntimeError("Authentication not configured")

        url = f"{self.base_url}{endpoint}"

        # Set default headers
        if "headers" not in kwargs:
            kwargs["headers"] = {}
        kwargs["headers"].setdefault("Accept", "application/json")
        kwargs["headers"].setdefault("Content-Type", "application/json")
        kwargs.setdefault("timeout", 30)

        # TASK-32894: all SEVEN production call sites (confluence_scraper
        # :78,150,214,376 and confluence_crawler :239,271,292) are GETs that
        # pass `params=`, so the `set(kwargs) <= {"headers","timeout"}`
        # predicate below was False at every one of them and the guarded
        # branch was unreachable: every real call took the raw
        # `session.request` path with no size cap and with redirects followed
        # while `session.auth` was still attached. Folding the query into the
        # URL makes the predicate true for the shapes production uses --
        # and the query string now reaches the egress check too -- without
        # widening it for an unrecognized kwarg.
        # Built by `requests`' OWN url preparation, not by hand (Qodo review
        # of #2800). This method's contract is "arguments to pass to
        # requests", so parity is the requirement, and appending after the
        # complete URL broke it for an endpoint carrying a fragment: the
        # query landed INSIDE the fragment and was never transmitted.
        # Endpoints interpolate a server-supplied `page_id`
        # (`f"/rest/api/content/{page_id}"`), so that is reachable input, not
        # a hypothetical. `prepare_url` puts the query before the fragment,
        # merges with an existing query, and keeps `doseq` semantics -- and
        # the fully prepared URL is still what the egress guard checks.
        params = kwargs.pop("params", None)
        if params:
            prepared = PreparedRequest()
            prepared.prepare_url(url, params)
            url = prepared.url

        trusted = origin_set(self.base_url)
        if method.upper() == "GET" and set(kwargs) <= {"headers", "timeout"}:
            # `guarded_fetch_requests` drives `self.session` directly
            # (`prepare_request`/`send`), so it needs the same serialization
            # as the raw branch -- `requests.Session` is not thread-safe and
            # `scrape_many` runs these in `asyncio.to_thread` workers. This
            # branch never took the lock because nothing reached it.
            with self._session_lock:
                response = guarded_fetch_requests(
                    url,
                    session=self.session,
                    max_bytes=MAX_FETCH_BYTES_PAGE,
                    trusted_origins=trusted,
                    timeout=kwargs["timeout"],
                    headers=kwargs["headers"],
                )
        else:
            # Non-GET calls: pre-check + timeout + no redirects + bounded body read.
            kwargs["allow_redirects"] = False
            kwargs["stream"] = True
            check_url_or_raise(url, trusted_origins=trusted)
            with self._session_lock:
                response = self.session.request(method, url, **kwargs)
                read_bounded_requests_response(
                    response, max_bytes=MAX_FETCH_BYTES_PAGE, url=url
                )

        # Log request details for debugging
        logger.debug(f"{method} {url} - Status: {response.status_code}")

        return response


def create_confluence_auth(base_url: str, config: Dict[str, Any]) -> ConfluenceAuth:
    """
    Factory function to create ConfluenceAuth instance from configuration

    Args:
        base_url: Confluence base URL
        config: Configuration dictionary with auth settings

    Returns:
        Configured ConfluenceAuth instance
    """
    from ...config import without_ciphertext

    auth_method = config.get("auth_method", "api_token")
    auth = ConfluenceAuth(base_url, AuthMethod(auth_method))

    # TASK-34100.4.1: a secret that is still `enc:` ciphertext (a session that
    # never unlocked, a copied config) reads as absent, so the environment
    # variable is used or the auth refuses; the ciphertext is never sent.
    if auth_method == "api_token":
        username = config.get("username") or os.getenv("CONFLUENCE_USERNAME")
        api_token = without_ciphertext(config.get("api_token")) or os.getenv(
            "CONFLUENCE_API_TOKEN"
        )
        auth.configure_api_token(username, api_token)

    elif auth_method == "basic":
        username = config.get("username") or os.getenv("CONFLUENCE_USERNAME")
        password = without_ciphertext(config.get("password")) or os.getenv(
            "CONFLUENCE_PASSWORD"
        )
        auth.configure_basic_auth(username, password)

    elif auth_method == "oauth":
        oauth_token = without_ciphertext(config.get("oauth_token")) or os.getenv(
            "CONFLUENCE_OAUTH_TOKEN"
        )
        auth.configure_oauth(oauth_token)

    elif auth_method == "cookies":
        browser = config.get("browser", "all")
        auth.configure_cookies(browser)

    else:
        auth.configure_from_env()

    return auth


#
# End of confluence_auth.py
#######################################################################################################################
