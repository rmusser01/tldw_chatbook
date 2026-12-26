"""Content-free briefing outcomes for Watchlists, demo and scheduled notices."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .briefing_service import (
    ERROR_CHAR_CAP,
    INTERRUPTED_ERROR,
    REVIEW_CHANGED_ERROR,
    STATUS_COMPLETE,
    STATUS_EMPTY,
    STATUS_FAILED,
    STATUS_GENERATING,
)


@dataclass(frozen=True)
class BriefingNotice:
    """A display-safe description, independent of the selected history row."""

    state: str
    title: str
    message: str
    severity: Literal["information", "warning"] = "information"


def briefing_notice(row: Mapping[str, object]) -> BriefingNotice:
    """Describe a persisted attempt without displaying provider responses.

    Args:
        row: Briefing status and optional error, including legacy raw errors.

    Returns:
        A fixed diagnosis and action. Never echoes text from a provider.
    """
    status = row.get("status")
    if status == STATUS_COMPLETE:
        return BriefingNotice(
            STATUS_COMPLETE, "Daily brief ready", "Briefing text written."
        )
    if status == STATUS_EMPTY:
        body = row.get("body_markdown")
        if isinstance(body, str) and body.startswith("Radar coverage incomplete · "):
            return BriefingNotice(
                STATUS_EMPTY,
                "Check Radar coverage",
                "Coverage incomplete. Open Reports for the affected runs.",
                "warning",
            )
        if isinstance(body, str) and body.startswith("Radar coverage complete · "):
            return BriefingNotice(
                STATUS_EMPTY,
                "No eligible items",
                "Radar coverage complete. See Reports for provider checks.",
            )
        return BriefingNotice(
            STATUS_EMPTY, "No new items", "No text was written for this check."
        )
    if status == STATUS_GENERATING:
        return BriefingNotice(
            STATUS_GENERATING, "Briefing in progress", "A briefing is being written."
        )
    error = str(row.get("error") or "").casefold()
    if error == INTERRUPTED_ERROR or status == "interrupted":
        return BriefingNotice(
            "interrupted",
            "Briefing interrupted",
            "Generation was interrupted. Review history before trying again.",
            "warning",
        )
    return BriefingNotice(
        STATUS_FAILED,
        "Briefing generation failed",
        safe_provider_failure(error),
        "warning",
    )


def safe_provider_failure(error: BaseException | str) -> str:
    """Return fixed guidance for a provider exception or a legacy stored error.

    Args:
        error: The transient provider failure or historical error text.

    Returns:
        A display-safe message. Prefer structured provider status over any
        remote text, which can contain credentials and unrelated status codes.
    """
    code = getattr(error, "status_code", None)
    if code == 401:
        hint = "401"
    elif code == 429:
        hint = "429"
    elif code in (408, 504) or isinstance(error, TimeoutError):
        hint = "timeout"
    else:
        hint = str(error)[:ERROR_CHAR_CAP].casefold()
    if hint == REVIEW_CHANGED_ERROR.casefold():
        return REVIEW_CHANGED_ERROR
    if "429" in hint or "rate limit" in hint:
        return "Provider rate limit reached. Wait before trying again."
    if "401" in hint or "unauthorized" in hint:
        return "Provider authorization failed (401 unauthorized). Check Settings ▸ Providers & Models."
    if "api key" in hint or "api_key" in hint or "credential" in hint:
        return "Check the API key in Settings ▸ Providers & Models."
    if "timed out" in hint or "timeout" in hint:
        return "Provider timed out. Check the connection and try again."
    return "Check Settings ▸ Providers & Models and try again."


def unresolved_failure(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find the newest failure since text was last written, newest row first."""
    for row in rows:
        if row.get("status") == STATUS_FAILED:
            return row
        if row.get("status") == STATUS_COMPLETE:
            break
    return None
