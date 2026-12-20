"""Read-only evidence for a Watchlist's next briefing (ADR-407)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Literal

from .briefing_selection import (
    MODE_CURATED,
    select_briefing_items,
    stored_selection_mode,
)
from .html_text import strip_control_characters

if TYPE_CHECKING:
    from ..DB.Subscriptions_DB import SubscriptionsDB

InputState = Literal[
    "no_scope",
    "no_sources",
    "unchecked",
    "checks_failed",
    "partial",
    "quiet",
    "needs_picks",
    "ready",
]
PREVIEW_LIMIT = 5
_LABEL_LIMIT = 120


@dataclass(frozen=True)
class BriefingInputs:
    """A bounded preview. Checked counts attempts, including failed checks."""

    watchlist_id: int | None
    state: InputState
    mode: str | None = None
    member_count: int = 0
    checked_count: int = 0
    failed_count: int = 0
    last_checked_at: str | None = None
    eligible_count: int = 0
    featured_count: int = 0
    overflow_count: int = 0
    titles: tuple[str, ...] = ()
    item_ids: tuple[int, ...] = ()
    check_targets: tuple[tuple[int, str], ...] = ()
    paused_count: int = 0
    overdue_count: int = 0
    last_successful_check: str | None = None

    def matches_review(self, other: BriefingInputs | None) -> bool:
        """Require the same selection and feed health, ignoring display timestamps."""
        return isinstance(other, BriefingInputs) and self == replace(
            other,
            last_checked_at=self.last_checked_at,
            last_successful_check=self.last_successful_check,
        )


def _label(value: str | None) -> str:
    text = " ".join(strip_control_characters(value or "").split()) or "Untitled"
    return text if len(text) <= _LABEL_LIMIT else text[: _LABEL_LIMIT - 1] + "…"


def check_state(
    member_count: int, checked_count: int, failed_count: int
) -> InputState | None:
    """Return a feed coverage warning, or None when every member succeeded."""
    if not member_count:
        return "no_sources"
    if not checked_count:
        return "unchecked"
    if checked_count == failed_count:
        return "checks_failed"
    if failed_count or checked_count < member_count:
        return "partial"
    return None


def inspect_inputs(
    db: SubscriptionsDB, watchlist_id: int | None, *, now: datetime
) -> BriefingInputs:
    """Inspect member health and preview the exact generation selection.

    Args:
        db: Local subscriptions store.
        watchlist_id: Selected named Watchlist, or None for a non-list scope.
        now: Clock used for the initial seven-day window.

    Returns:
        Selection identity and bounded display labels without bodies or URLs.
    """
    if watchlist_id is None:
        return BriefingInputs(None, "no_scope")
    with db.transaction() as conn:
        mode = stored_selection_mode(db, watchlist_id)
        health = db.briefing_member_health(watchlist_id)
        warning = check_state(
            health["member_count"], health["checked_count"], health["failed_count"]
        )
        if warning == "no_sources":
            return BriefingInputs(watchlist_id, warning, mode)
        # A previously successful check may be overdue. Use each source's
        # own interval, independent of the timing of briefing generation.
        rows = conn.execute(
            """WITH coverage AS (
                 SELECT s.id, s.name, s.is_active AND NOT s.is_paused AS polling, s.last_checked,
                        s.last_successful_check,
                        (s.last_checked IS NULL OR s.last_successful_check IS NULL
                         OR s.consecutive_failures > 0 OR s.last_successful_check != s.last_checked) AS failed,
                        (s.last_checked IS NOT NULL AND
                         unixepoch(?) - unixepoch(s.last_checked) >= s.check_frequency) AS overdue
                 FROM watchlist_sources ws JOIN subscriptions s ON s.id = ws.subscription_id
                 WHERE ws.watchlist_id = ?
               )
               SELECT id, name, failed, overdue,
                      MAX(datetime(last_successful_check)) OVER () AS latest_success,
                      SUM(NOT polling) OVER () AS paused_count,
                      SUM(overdue) OVER () AS overdue_count
               FROM coverage
               ORDER BY failed DESC, overdue DESC, last_checked, id LIMIT ?""",
            (now.isoformat(), watchlist_id, PREVIEW_LIMIT),
        ).fetchall()
        targets = tuple(
            (row["id"], _label(row["name"]))
            for row in rows
            if row["failed"] or row["overdue"]
        )
        selection = select_briefing_items(db, watchlist_id, mode=mode, now=now)
    state: InputState = "ready"
    if not selection.items:
        state = "needs_picks" if mode == MODE_CURATED else "quiet"
    return BriefingInputs(
        watchlist_id,
        warning or state,
        mode,
        **health,
        eligible_count=len(selection.items),
        featured_count=len(selection.featured_ids),
        overflow_count=selection.overflow_count,
        titles=tuple(_label(item["title"]) for item in selection.items[:PREVIEW_LIMIT]),
        item_ids=tuple(item["item_id"] for item in selection.items),
        check_targets=targets,
        paused_count=rows[0]["paused_count"] or 0,
        overdue_count=rows[0]["overdue_count"] or 0,
        last_successful_check=rows[0]["latest_success"],
    )
