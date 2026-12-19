"""Validate a daily wall-clock time pinned to a named IANA zone.

Kernel-level so ``DB/Subscriptions_DB.py`` can check a Watchlist's stored
briefing time without importing a Scheduling service: the layer map
(``Docs/Architecture/layer-map.md``) lets DB import the kernel, not domain
services (TASK-47820). ``Scheduling/services/briefing_clock.py`` re-exports
``validate_daily_time`` for its existing importers.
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
