"""Schedule review and receipts for the Watchlists reader."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ...Scheduling.services.briefing_projection import next_briefing_eligibility


def interval_label(seconds: int | None) -> str:
    """Keep the full unit visible even for older custom values."""
    return {
        43_200: "Every 12 hours",
        86_400: "Every 24 hours",
        604_800: "Every 7 days",
    }.get(seconds, f"Every {seconds} seconds")


def daily_label(row: Mapping[str, Any]) -> str | None:
    """Read either a saved row or the local command receipt."""
    clock = row.get("time_of_day") or row.get("briefing_local_time")
    zone = row.get("timezone") or row.get("briefing_timezone")
    return f"daily at {clock} {zone}" if clock else None


def briefing_cadence_argument(seconds: int | None) -> str | int:
    """Return the command vocabulary for one UI cadence value."""
    return {
        None: "off",
        43_200: "every_12_hours",
        86_400: "every_24_hours",
        604_800: "every_7_days",
    }.get(seconds, seconds if seconds is not None else "off")


def briefing_schedule_receipt(
    payload: Mapping[str, Any],
    *,
    saved: bool,
    gate_enabled: bool,
    scheduler_running: bool,
) -> str:
    """Format stored or just-saved schedule state as one compact receipt."""
    seconds = payload.get("cadence_seconds", payload.get("briefing_cadence_seconds"))
    cadence = payload.get("cadence")
    if cadence is None:
        cadence = briefing_cadence_argument(seconds if type(seconds) is int else None)
    fixed = daily_label(payload)
    if fixed:
        cadence = "daily_local"
    cadence_label = fixed or ("Off" if cadence == "off" else interval_label(seconds))
    limitation = "Schedules run while the app is open."
    history = _schedule_history_copy(payload)
    name = payload.get("collection_name") or payload.get("name")
    if name and (saved or cadence != "off"):
        cadence_label += f" for {name}"
    eligibility = ""
    if cadence != "off":
        inputs = getattr(
            payload.get("input_snapshot"), "state", payload.get("input_state")
        )
        if inputs == "no_sources":
            gating = "" if gate_enabled else " Scheduled briefings are off in Settings."
            return (
                f"Automation: {cadence_label} · blocked until a feed is added."
                f"{gating} {history}"
            )
        if inputs in ("unchecked", "checks_failed"):
            eligibility = "Waiting for a successful feed check. Use Check now."
        else:
            next_value = payload.get("next_eligible_at")
            if next_value is None:
                try:
                    next_value = next_briefing_eligibility(dict(payload))
                except (TypeError, ValueError, OverflowError, KeyError):
                    next_value = None
            display = payload.get("next_eligible_display") or local_schedule_time(
                next_value
            )
            eligibility = (
                f"Next attempt eligible at: {display}."
                if next_value is not None
                else "Next attempt unavailable. Edit the time zone or choose an interval."
            )

    if saved and cadence == "off":
        return (
            f"Automation: saved {cadence_label}. Feed checks and history stay unchanged. "
            f"Work already in progress can finish. {history}"
        )
    if not gate_enabled:
        return (
            f"Automation: {'saved ' if saved else ''}{cadence_label}, but scheduled briefings are turned off "
            f"in Settings; the stored cadence is inactive. {limitation}"
            f" {eligibility} {history}"
        )
    if cadence == "off":
        return (
            f"Automation: {'saved ' if saved else ''}Off for this collection. {limitation} "
            f"{history}"
        )
    if payload.get("briefing_route_ready") is False:
        return (
            f"Automation: {'saved ' if saved else ''}{cadence_label} · needs attention. "
            f"Review provider setup in Settings. {history}"
        )
    if not saved:
        if not scheduler_running:
            attention = "stored; scheduler stopped"
        elif payload.get("readiness") == "reload_pending":
            attention = "stored, reload not yet acknowledged"
        elif payload.get("readiness") == "active":
            attention = "active"
        else:
            attention = "stored"
        return (
            f"Automation: {cadence_label} · {attention}. {limitation} "
            f"{eligibility} {history}"
        )
    if payload.get("reload_acknowledged"):
        return (
            f"Automation: saved {cadence_label} · active, scheduler reloaded. "
            f"{limitation} {eligibility} {history}"
        )
    if not scheduler_running:
        return (
            f"Automation: saved {cadence_label}; the scheduler is stopped and will load "
            f"it when Chatbook next runs. {limitation} {eligibility} {history}"
        )
    if payload.get("reload_requested"):
        return (
            f"Automation: saved {cadence_label}; scheduler reload requested but not yet "
            f"acknowledged. {limitation} {eligibility} {history}"
        )
    return (
        f"Automation: saved {cadence_label}; scheduler reload was not requested. "
        f"Review Settings. {limitation} {eligibility} {history}"
    )


def local_schedule_time(value: object) -> str:
    """Render a stored UTC timestamp in the user's local timezone."""
    if value is None:
        return "Never"
    try:
        parsed = (
            value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
        )
    except (TypeError, ValueError):
        return "Unknown"
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone().strftime("%Y-%m-%d %H:%M %Z")


def _schedule_history_copy(payload: Mapping[str, Any]) -> str:
    """Show the rolling anchor and last written text independently."""
    return (
        f"Last attempt: {local_schedule_time(payload.get('last_attempt_at'))}. "
        f"Last text written: {local_schedule_time(payload.get('last_written_at'))}."
    )


def briefing_history_state(rows: list[dict[str, Any]]) -> tuple[str, str]:
    """Describe the latest attempt independently of the selected history row.

    Args:
        rows: The current Watchlist's briefing records, newest first.

    Returns:
        Pane state and a safe, dated diagnosis. Quiet checks retain the most
        recent failure until a later attempt actually writes text.
    """
    from ...Subscriptions.briefing_outcomes import briefing_notice, unresolved_failure
    from ...Subscriptions.briefing_service import STATUS_COMPLETE

    if not rows or rows[0].get("status") == STATUS_COMPLETE:
        return "idle", ""

    def describe(row: dict[str, Any]) -> str:
        notice = briefing_notice(row)
        when = local_schedule_time(row.get("created_at"))
        return f"{notice.title} · {when}. {notice.message}"

    latest = rows[0]
    message = describe(latest)
    failure = unresolved_failure(rows)
    if failure is not None and failure is not latest:
        message += f" {describe(failure)}"
    return ("failed" if failure is latest else "attempt"), message
