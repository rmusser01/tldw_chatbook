"""Schedule review and receipts for the Watchlists reader."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from ...Scheduling.services.briefing_projection import next_briefing_eligibility
from ...Subscriptions.briefing_readiness import BriefingInputs


def interval_label(seconds: int | None) -> str:
    """Keep the full unit visible even for older custom values."""
    if seconds and seconds > 86_400 and seconds % 86_400 == 0:
        return f"Every {seconds // 86_400} days"
    if seconds and seconds % 3_600 == 0:
        hours = seconds // 3_600
        return f"Every {hours} hour{'' if hours == 1 else 's'}"
    return f"Every {seconds} seconds"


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


def feed_check_status(
    inputs: BriefingInputs, enabled: bool, intervals: str = ""
) -> str:
    """Separate feed polling, coverage and successful refresh from writing."""
    if not inputs.member_count:
        return "Feed checks · No feeds. Add or link a feed."
    paused = inputs.paused_count
    all_paused = paused == inputs.member_count
    policy = f"every {intervals}" if intervals else "on"
    if not enabled:
        policy = "off in Settings"
    elif all_paused:
        policy = "all paused"
    parts = ["Feed checks", policy]
    for count, label in (
        (paused, "paused"),
        (inputs.member_count - inputs.checked_count, "never checked"),
        (inputs.failed_count, "failed"),
        (inputs.overdue_count, "overdue"),
    ):
        if count:
            parts.append(f"{count} {label}")
    parts.append(
        f"Last successful check {local_schedule_time(inputs.last_successful_check)}"
    )
    if not enabled or paused:
        parts.append("Check manually in Sources → select feed → Check now")
    return " · ".join(parts)


def briefing_schedule_receipt(
    payload: Mapping[str, Any],
    *,
    saved: bool,
    gate_enabled: bool,
    scheduler_running: bool,
) -> str:
    """Show the writing clock, polling health and history independently."""
    timing = _timing_receipt(payload, saved, gate_enabled, scheduler_running)
    inputs = payload.get("input_snapshot")
    lines = [timing]
    if inputs is not None:
        lines.append(feed_check_status(inputs, payload.get("polling", True)))
    scheduled = (
        daily_label(payload)
        or payload.get("cadence_seconds")
        or payload.get("briefing_cadence_seconds")
    )
    if (
        payload.get("last_attempt_at")
        or payload.get("last_written_at")
        or saved
        or scheduled
    ):
        lines.append(schedule_history_copy(payload))
    if saved and scheduled:
        lines.append(
            "Read the next text via Ctrl+5 → Open latest or Library Reports. "
            "Stop in Briefings → Turn off briefing."
        )
    return "\n".join(lines)


def _timing_receipt(
    payload: Mapping[str, Any], saved: bool, gate_enabled: bool, scheduler_running: bool
) -> str:
    seconds = payload.get("cadence_seconds", payload.get("briefing_cadence_seconds"))
    cadence = payload.get("cadence")
    if cadence is None:
        cadence = briefing_cadence_argument(seconds if type(seconds) is int else None)
    fixed = daily_label(payload)
    if fixed:
        cadence = "daily_local"
    cadence_label = fixed or ("Off" if cadence == "off" else interval_label(seconds))
    limitation = "Schedules run while the app is open."
    name = payload.get("collection_name") or payload.get("name") or "this Watchlist"
    label = f"Automation: {'saved ' if saved else ''}{cadence_label} for {name}"
    if cadence == "off":
        if saved:
            return (
                f"{label}. History and feed checks stay unchanged. Work in progress can finish. "
                "Sources → select feed → Inspector → Pause feed checks requires separate confirmation for shared feeds."
            )
        return (
            f"Off for {name} · History kept · Sources → Inspector → Pause feed checks"
        )

    state = getattr(payload.get("input_snapshot"), "state", payload.get("input_state"))
    if state == "no_sources":
        eligibility = "Next attempt blocked until a feed is added."
    elif state in ("unchecked", "checks_failed"):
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

    if not gate_enabled:
        attention = (
            "Scheduled briefings are off in Settings. The stored cadence is inactive"
        )
    elif not scheduler_running:
        attention = "scheduler is stopped" if saved else "scheduler stopped"
    elif (
        saved
        and not payload.get("reload_requested")
        and not payload.get("reload_acknowledged")
    ):
        attention = "scheduler reload was not requested. Review Settings"
    elif payload.get("readiness") == "reload_pending" or (
        saved and not payload.get("reload_acknowledged")
    ):
        attention = "scheduler reload not yet acknowledged"
    elif payload.get("readiness") == "active" or payload.get("reload_acknowledged"):
        attention = "active"
    else:
        attention = "stored"
    if payload.get("briefing_route_ready") is False:
        attention = (
            "needs attention. Review provider setup in Settings"
            if attention == "active"
            else f"{attention}. Provider needs attention in Settings"
        )
    if attention == "active" and not eligibility.startswith("Next attempt eligible"):
        attention = "stored"
    return f"{eligibility} {label} · {attention}. {limitation}"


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


def schedule_history_copy(payload: Mapping[str, Any]) -> str:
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
