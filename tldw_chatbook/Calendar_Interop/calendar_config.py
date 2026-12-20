"""Lazy-safe configuration helpers for local Calendar preferences (ADR-414)."""

from __future__ import annotations

import os

CALENDAR_CONFIG_SECTION = "calendar"
AUTO_SYNC_CALDAV_ON_OPEN_KEY = "auto_sync_caldav_on_open"
AUTO_SYNC_CALDAV_ON_OPEN_ENV = "TLDW_CALENDAR_AUTO_SYNC_CALDAV_ON_OPEN"


def get_auto_sync_caldav_on_open(default: bool = False) -> bool:
    """Return whether overdue local CalDAV bindings auto-sync on Calendar open.

    Precedence: non-empty ``TLDW_CALENDAR_AUTO_SYNC_CALDAV_ON_OPEN`` env var,
    then ``[calendar] auto_sync_caldav_on_open`` in ``config.toml``, then
    ``default`` (``False``).
    """
    from tldw_chatbook import config as _config

    raw_env = os.getenv(AUTO_SYNC_CALDAV_ON_OPEN_ENV, "").strip()
    if raw_env:
        return _config.coerce_bool_setting(raw_env, default)
    value = _config.get_cli_setting(
        CALENDAR_CONFIG_SECTION, AUTO_SYNC_CALDAV_ON_OPEN_KEY, default
    )
    return _config.coerce_bool_setting(value, default)


def set_auto_sync_caldav_on_open(enabled: bool) -> bool:
    """Persist ``[calendar] auto_sync_caldav_on_open`` to the CLI config file."""
    from tldw_chatbook import config as _config

    return _config.save_setting_to_cli_config(
        CALENDAR_CONFIG_SECTION, AUTO_SYNC_CALDAV_ON_OPEN_KEY, bool(enabled)
    )


__all__ = [
    "AUTO_SYNC_CALDAV_ON_OPEN_ENV",
    "AUTO_SYNC_CALDAV_ON_OPEN_KEY",
    "CALENDAR_CONFIG_SECTION",
    "get_auto_sync_caldav_on_open",
    "set_auto_sync_caldav_on_open",
]
