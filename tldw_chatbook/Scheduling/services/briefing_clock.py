"""Pure civil-time calculations for a Watchlist's pinned calendar."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def schedule_kind(row: Mapping[str, Any]) -> Literal["off", "interval", "daily_local"]:
    """Derive the single saved mode without treating broken fixed data as Off."""
    if any(
        row.get(key) is not None
        for key in (
            "briefing_local_time",
            "briefing_timezone",
            "briefing_activated_at",
            "briefing_last_claimed_date",
        )
    ):
        if row.get("briefing_cadence_seconds") is not None:
            raise ValueError("Choose either a daily time or an interval.")
        return "daily_local"
    return "interval" if row.get("briefing_cadence_seconds") is not None else "off"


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


def daily_slot(day: date, hhmm: str, timezone: str) -> datetime | None:
    """Resolve the earliest UTC occurrence, advancing through gaps within day."""
    zone = validate_daily_time(hhmm, timezone)
    wall = datetime.fromisoformat(f"{day.isoformat()}T{hhmm}")
    while wall.date() == day:
        candidates = (
            wall.replace(tzinfo=zone, fold=fold).astimezone(UTC) for fold in (0, 1)
        )
        chosen = min(
            (t for t in candidates if t.astimezone(zone).replace(tzinfo=None) == wall),
            default=None,
        )
        if chosen is not None:
            return chosen
        wall += timedelta(minutes=1)
    return None


def next_daily_slot(
    *,
    now: datetime,
    activated_at: datetime,
    last_claimed: date | None,
    hhmm: str,
    timezone: str,
) -> datetime:
    """Return today's outstanding slot or a later one, strictly after activation."""
    if now.utcoffset() is None or activated_at.utcoffset() is None:
        raise ValueError("Activation and current time must include a UTC offset.")
    zone = validate_daily_time(hhmm, timezone)
    day = max(now.astimezone(zone).date(), activated_at.astimezone(zone).date())
    if last_claimed is not None:
        day = max(day, last_claimed + timedelta(days=1))
    while True:
        instant = daily_slot(day, hhmm, timezone)
        if instant is not None and instant > activated_at.astimezone(UTC):
            return instant
        day += timedelta(days=1)
