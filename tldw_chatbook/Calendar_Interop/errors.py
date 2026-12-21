"""Typed Calendar domain exceptions."""

from __future__ import annotations


class CalendarError(Exception):
    """Base error for local and server Calendar operations."""


class CalendarNotFound(CalendarError):
    """Raised when a calendar, external account, or external binding is missing."""


class CalendarItemNotFound(CalendarError):
    """Raised when a calendar item or link is missing."""


class CalendarPermissionDenied(CalendarError):
    """Raised when the actor lacks permission or role scope."""


class CalendarReadOnlyError(CalendarError):
    """Raised when attempting to mutate a provider-owned or projected item."""


class CalendarValidationError(CalendarError):
    """Raised on invalid Calendar input, recurrence rule, timezone, or query window."""


class CalendarSyncError(CalendarError):
    """Raised on external CalDAV account/binding/sync failures."""


class CalendarAuthError(CalendarSyncError):
    """Raised when an external CalDAV server rejects credentials (HTTP 401/403)."""


class CalendarCredentialStoreError(CalendarSyncError):
    """Raised when the secure OS keyring backend is unavailable or fails."""

    reason_code = "credential_store_unavailable"


class CalendarRouteDisabledError(CalendarError):
    """Raised when the companion server has not enabled the opt-in /api/v1/calendar route."""


class CalendarRateLimitError(CalendarError):
    """Raised when the companion server returns HTTP 429 for a Calendar endpoint."""
