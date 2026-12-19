"""Project one local Watchlist schedule into a scheduler job.

Daily slots follow their stored IANA calendar. Intervals follow the latest
attempt, including failed or manual runs. Both require checked membership.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, NoReturn

from tldw_chatbook.DB.Subscriptions_DB import SubscriptionsDB
from tldw_chatbook.Scheduling.models import BriefingTask, TaskStatus

#: The one place this project's briefing scheduled-task ids are built AND
#: parsed. `watchlist_projection.py`/`watchlist_check_handler.py` hold two
#: independent copies of the "watchlist:" prefix -- one hardcoded literal in
#: each module -- that happen to agree today but could silently drift apart
#: (the 2b lesson this module exists not to repeat). `briefing_handler.py`
#: imports `BRIEFING_TASK_PREFIX` and `parse_briefing_task_id` from here
#: rather than holding its own copy, so there is exactly one definition of
#: the id shape for both the write side (below) and the read side.
BRIEFING_TASK_PREFIX = "briefing"


def has_successful_feed_check(health: dict[str, Any]) -> bool:
    """Allow partial coverage, but never interpret all-failed checks as quiet."""
    return health["checked_count"] > health["failed_count"]


def parse_briefing_task_id(task_id: Any) -> int | None:
    """Extract the numeric watchlist id from a `briefing:<id>` task id.

    The one parser for this id shape -- see `BRIEFING_TASK_PREFIX`'s own
    docstring for why it lives here rather than being reimplemented in
    `briefing_handler.py`.

    Args:
        task_id: The scheduled task's `id` field, expected to look like
            `"briefing:<watchlist_id>"`.

    Returns:
        The parsed watchlist id, or `None` if `task_id` is not a string,
        has no `:`, has the wrong prefix, or the suffix is not an integer.
    """
    if not isinstance(task_id, str) or ":" not in task_id:
        return None
    prefix, raw_id = task_id.split(":", 1)
    if prefix != BRIEFING_TASK_PREFIX:
        return None
    try:
        return int(raw_id)
    except ValueError:
        return None


def _parse_iso_timestamp(value: str | datetime | None) -> datetime | None:
    """Normalize a `last_completed_at` value to a timezone-aware datetime.

    `SubscriptionsDB` timestamps come back as naive `CURRENT_TIMESTAMP`
    strings (`"2020-01-01 00:00:00"`, no `T`, no offset), which
    `datetime.fromisoformat` accepts as of Python 3.11. This mirrors
    `watchlist_projection._parse_iso_timestamp` byte for byte -- kept as
    its own small copy rather than importing a private helper across an
    otherwise-unrelated module, since the two-copies-drift lesson this
    module exists to avoid is specifically about the id prefix/parser (an
    explicit, named, tested contract), not this generic timestamp shim.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value
    try:
        parsed = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def next_briefing_eligibility(
    row: dict[str, Any], *, now: datetime | None = None
) -> datetime:
    """Return one schedule row's next eligible instant in UTC.

    Daily schedules ignore manual attempts. For intervals the latest attempt
    wins regardless of outcome. A never-attempted interval
    is eligible immediately. This is shared by the queue projection and the
    schedule mutation receipt so those surfaces cannot disagree.

    Args:
        row: Schedule row containing cadence and attempt/success timestamps.
        now: Injected fallback for a never-attempted schedule.

    Returns:
        The next eligible timezone-aware UTC instant.
    """
    current = now if now is not None else datetime.now(timezone.utc)
    from .briefing_clock import next_daily_slot, schedule_kind

    kind = schedule_kind(row)
    if kind == "off":
        raise ValueError("This briefing schedule is off.")
    if kind == "daily_local":
        activated = row.get("briefing_activated_at")
        if isinstance(activated, str):
            activated = datetime.fromisoformat(activated)
        if not isinstance(activated, datetime):
            raise ValueError("Missing daily schedule activation.")
        last = row.get("briefing_last_claimed_date")
        return next_daily_slot(
            now=current,
            activated_at=activated,
            last_claimed=date.fromisoformat(last) if last is not None else None,
            hhmm=row.get("briefing_local_time"),
            timezone=row.get("briefing_timezone"),
        )
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    last_completed = _parse_iso_timestamp(
        row.get("last_completed_at", row.get("last_success_at"))
    )
    last_attempt = _parse_iso_timestamp(row.get("last_attempt_at"))
    last_activity = max(
        (value for value in (last_completed, last_attempt) if value is not None),
        default=None,
    )
    if last_activity is None:
        return current.astimezone(timezone.utc)
    return (
        last_activity.astimezone(timezone.utc)
        + timedelta(seconds=int(row["briefing_cadence_seconds"]))
    ).astimezone(timezone.utc)


def _local_date(row: dict[str, Any], instant: datetime) -> str | None:
    """Return a calendar identity only for a fixed time."""
    from zoneinfo import ZoneInfo

    if row.get("briefing_local_time") is None:
        return None
    return instant.astimezone(ZoneInfo(row["briefing_timezone"])).date().isoformat()


class BriefingNotDue(Exception):
    """An obsolete or blocked invocation. No generation or failure notice."""


class ReprojectBriefing(BriefingNotDue):
    """Replace a stale queue entry with the next eligible occurrence."""


@dataclass(frozen=True)
class ScheduledBriefingClaim:
    """Evidence and live guards rechecked after acquiring SQLite's write lock."""

    revision: int
    due_local_date: str | None
    clock: Callable[[], datetime]
    admission_open: Callable[[], bool]

    def check(self, row: dict[str, Any] | None, preset_id: int | None) -> datetime:
        """Return actual admission time or reject a stale projection."""
        if (
            not row
            or row["briefing_schedule_revision"] != self.revision
            or row["default_briefing_preset_id"] != preset_id
            or not has_successful_feed_check(row)
            or not self.admission_open()
        ):
            raise BriefingNotDue
        now = self.clock()
        try:
            due = next_briefing_eligibility(row, now=now)
        except (ValueError, OverflowError) as exc:
            raise BriefingNotDue from exc
        if due > now or _local_date(row, due) != self.due_local_date:
            raise ReprojectBriefing
        return now.astimezone(timezone.utc)

    def refuse(self) -> NoReturn:
        """Refuse an occurrence another writer claimed first.

        The store calls this under its write lock when the date claim loses,
        so the briefing it inserted rolls back. Raising here keeps the
        Scheduling exception out of the DB layer (TASK-47810).
        """
        raise BriefingNotDue


class BriefingProjection:
    """Project active clocks independently so one broken zone cannot block others."""

    def __init__(self, subscriptions_db: SubscriptionsDB) -> None:
        self.subscriptions_db = subscriptions_db

    def list_jobs(
        self, owner_id: str = "local", *, now: datetime | None = None
    ) -> list[BriefingTask]:
        """Return one job per saved clock with usable feed checks."""
        current = now if now is not None else datetime.now(timezone.utc)
        jobs = []
        for row in self.subscriptions_db.list_briefing_schedules():
            if not has_successful_feed_check(row):
                continue
            try:
                due = next_briefing_eligibility(row, now=current)
            except (ValueError, OverflowError):
                # Still available to repair or disable via the saved settings.
                continue
            wid = row["watchlist_id"]
            jobs.append(
                BriefingTask(
                    id=f"{BRIEFING_TASK_PREFIX}:{wid}",
                    title=row.get("name") or f"Watchlist {wid}",
                    type="briefing_job",
                    status=TaskStatus.WAITING,
                    next_run_at=due,
                    schedule_revision=row.get("briefing_schedule_revision", 0),
                    due_local_date=_local_date(row, due),
                    owner_id=owner_id,
                )
            )
        return jobs
