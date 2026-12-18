"""Recoverable failures and diagnostic context for the Watchlists screen."""

import sqlite3

from httpx import HTTPError
from loguru import logger as loguru_logger
from textual.app import ScreenError
from textual.css.query import NoMatches
from textual.dom import DOMError

from ...DB.Subscriptions_DB import SubscriptionError
from ...runtime_policy.types import PolicyDeniedError
from ...Subscriptions.security import SecurityError
from ...tldw_api.exceptions import TLDWAPIError
from ...Utils.egress import EgressBlockedError, EgressFetchError

logger = loguru_logger.bind(module="WatchlistsCollectionsScreen")

# Local snapshots can race row deletion, store maintenance, and policy
# changes. Record normalization can also fail on incomplete or malformed rows.
LOCAL_ERRORS = (
    sqlite3.Error,
    SubscriptionError,
    PolicyDeniedError,
    OSError,
    RuntimeError,
    LookupError,
    TypeError,
    ValueError,
)
# The controller can route to either local storage or a server.
BACKEND_ERRORS = (*LOCAL_ERRORS, TLDWAPIError, HTTPError)
SOURCE_ERRORS = (*BACKEND_ERRORS, SecurityError, EgressBlockedError, EgressFetchError)
PANE_ERRORS = (NoMatches, DOMError, ScreenError, RuntimeError, ValueError, LookupError)
