"""The rule a Watchlist's stored daily briefing clock must meet.

``SubscriptionsDB.set_watchlist_briefing_settings`` refuses a clock this
rejects, beside the HH:MM CHECK constraint on the same ``watchlists`` columns.
It lives in the DB layer so the store owns its own write rule without importing
the Scheduling layer (TASK-47810); ``Scheduling/services/briefing_clock.py``
builds its slot arithmetic on it.
"""

from __future__ import annotations

import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def validate_daily_time(hhmm: str, timezone: str) -> ZoneInfo:
    """Validate a wall minute and named zone. Raise ValueError if unavailable."""
    if not isinstance(hhmm, str) or not re.fullmatch(
        r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", hhmm
    ):
        raise ValueError("Enter a time from 00:00 to 23:59.")
    if (
        not isinstance(timezone, str)
        or not timezone
        or timezone in {"localtime", "posixrules"}
        or timezone.startswith(("right/", "posix/"))
    ):
        raise ValueError("Choose a named IANA time zone.")
    try:
        return ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ValueError(
            "Time zone unavailable. Choose another zone or install tzdata."
        ) from exc
