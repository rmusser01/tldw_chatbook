"""Local draft and explicit, revision-checked activation for briefing schedules."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import available_timezones

from loguru import logger
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Select, Static

from ...Scheduling.services.briefing_clock import schedule_kind, validate_daily_time
from ...Scheduling.services.briefing_projection import next_briefing_eligibility
from ...Subscriptions.db_offload import run_db_off_loop
from ...Widgets.modal_dismissal import SafeModalDismissMixin
from ...config import get_cli_setting
from .artifacts_pane import briefing_provider_display
from .briefing_receipts import (
    briefing_cadence_argument,
    daily_label,
    interval_label,
    local_schedule_time,
)

if TYPE_CHECKING:
    from ..Screens.watchlists_collections_screen import WatchlistsCollectionsScreen

_INTERVALS = (43_200, 86_400, 604_800)
_MIN_SECONDS, _MAX_SECONDS = 3600, 2_678_400


def _zones() -> tuple[list[str], str]:
    """Only suggest a device zone when its IANA key can be established."""
    zones = available_timezones() - {"localtime", "posixrules"}
    device = os.environ.get("TZ")
    if device is None:
        try:
            device = str(Path("/etc/localtime").resolve(strict=True)).partition(
                "/zoneinfo/"
            )[2]
        except (RuntimeError, OSError):
            device = ""
    return sorted(zones), device if device in zones else ""


def _now() -> datetime:
    return datetime.now(UTC)


def _duration(seconds: int) -> str:
    for unit, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        if seconds % size == 0:
            n = seconds // size
            return f"{n} {unit}{'' if n == 1 else 's'}"
    raise ValueError("Invalid check frequency")


def _read_review(
    screen: WatchlistsCollectionsScreen, db: Any, wid: int
) -> dict[str, Any]:
    """Retain member identities as well as counts across the review boundary."""
    with db.transaction() as conn:
        row, _, _ = screen._read_watchlist_briefing_state(db, wid)
        if not row:
            raise ValueError("Watchlist unavailable")
        row["feeds"] = tuple(
            tuple(source)
            for source in conn.execute(
                """SELECT s.id, s.check_frequency, s.is_active AND NOT s.is_paused
                   FROM watchlist_sources ws JOIN subscriptions s ON s.id=ws.subscription_id
                   WHERE ws.watchlist_id=? ORDER BY s.id""",
                (wid,),
            )
        )
    row["gate"] = screen._briefing_schedules_enabled()
    row["polling"] = bool(
        get_cli_setting("scheduling", "watchlist_checks_enabled", True)
    )
    row["running"] = bool(getattr(screen._scheduler_loop(), "running", False))
    return row


def _current(screen: WatchlistsCollectionsScreen, db: Any, wid: int) -> bool:
    return (
        screen._dom_is_live
        and screen.active_section == "artifacts"
        and screen.runtime_backend == "local"
        and screen._briefings_db() is db
        and screen._briefing_watchlist_id() == wid
    )


async def open_schedule(
    screen: WatchlistsCollectionsScreen, wid: int, *, turn_off: bool
) -> None:
    """Read committed settings off-loop, then open the same editor for both paths."""
    db = screen._briefings_db()
    if not db or not _current(screen, db, wid):
        return
    try:
        async with screen._briefing_settings_write_lock:
            row = await run_db_off_loop(db, _read_review, screen, db, wid)
        zones, device = await asyncio.to_thread(_zones)
    except Exception as exc:  # noqa: BLE001 - report a safe local read failure
        logger.warning("Briefing review failed for {} ({})", wid, type(exc).__name__)
        screen._notify_watchlists(
            "Reload Briefings to review the schedule.", severity="error"
        )
        return
    if _current(screen, db, wid) and screen.app.screen is screen:
        await screen.app.push_screen(
            BriefingScheduleDialog(screen, db, row, zones, device, turn_off=turn_off)
        )


def _review_copy(row: dict[str, Any]) -> str:
    inputs = row["input_snapshot"]
    intervals = sorted(
        {
            seconds
            for _, seconds, active in row["feeds"]
            if active and type(seconds) is int and seconds > 0
        }
    )
    checks = ", ".join(_duration(value) for value in intervals[:4])
    if len(intervals) > 4:
        checks += " and other intervals"
    polling = f"every {checks}" if checks and row["polling"] else "off"
    mode = {
        "auto": "Automatic",
        "curated": "Queued picks only",
        "auto_featured": "Automatic + featured",
    }.get(inputs.mode, "Review selection mode")
    saved = daily_label(row) or (
        interval_label(row["briefing_cadence_seconds"])
        if row["briefing_cadence_seconds"]
        else "Off"
    )
    provider = briefing_provider_display(
        row["provider_setup"], (row["last_written"] or {}).get("model_used") or ""
    )
    return (
        f"Saved · {saved}\n"
        f"Feed checks · {polling} · {inputs.paused_count} paused · Last checked {local_schedule_time(inputs.last_checked_at)}\n"
        f"{inputs.checked_count} of {inputs.member_count} feeds checked · {inputs.failed_count} failed · "
        f"{inputs.eligible_count} eligible items · {mode}\n"
        f"{provider}\n"
        f"Text in Watchlists → {row['name']} → Briefings and Library → Reports. "
        "Stop with Turn off briefing in Briefings."
    )


def _attempts(
    row: dict[str, Any], draft: dict[str, Any], now: datetime
) -> tuple[str, datetime | None, bool]:
    """Project the reviewed draft and a subsequent attempt through the real clock."""
    candidate = dict(row)
    if draft["cadence"] == "off":
        return (
            "On request only. Feed checks, membership, presets and history stay unchanged. "
            "A briefing already in progress can finish.",
            None,
            False,
        )
    daily = draft["cadence"] == "daily_local"
    if daily:
        hhmm, zone = draft["time_of_day"], draft["timezone"]
        tz = validate_daily_time(hhmm, zone)
        if (row["briefing_local_time"], row["briefing_timezone"]) != (hhmm, zone):
            candidate.update(
                briefing_cadence_seconds=None,
                briefing_local_time=hhmm,
                briefing_timezone=zone,
                briefing_activated_at=now,
                briefing_last_claimed_date=None,
            )
    else:
        candidate.update(
            briefing_cadence_seconds=draft["cadence"],
            briefing_local_time=None,
            briefing_timezone=None,
            briefing_activated_at=None,
            briefing_last_claimed_date=None,
        )
    due = next_briefing_eligibility(candidate, now=now)
    if daily:
        candidate["briefing_last_claimed_date"] = due.astimezone(tz).date().isoformat()

        def display(instant: datetime) -> str:
            wall = instant.astimezone(tz)
            device = (
                f" ({local_schedule_time(instant)} on device)"
                if wall.utcoffset() != instant.astimezone().utcoffset()
                else ""
            )
            return f"{wall:%Y-%m-%d %H:%M} {zone}{device}"

        rules = (
            "Reopen later that day to catch up once. Older days are skipped. "
            "Use the first repeated minute or the next valid minute that day. "
            "Failed or quiet attempts use the slot. Manual attempts leave this time fixed."
        )
    else:
        display = local_schedule_time
        candidate["last_attempt_at"] = max(due, now)
        rules = "Reopen to catch up once. Each attempt, including manual generation, resets the interval."
    following = next_briefing_eligibility(candidate, now=now)
    immediate = (
        not daily and not row["last_attempt_at"] and not row["last_completed_at"]
    )
    first = (
        "First attempt now"
        if immediate
        else (
            f"Due now (originally {display(due)})"
            if due <= now
            else f"Next attempt · {display(due)}"
        )
    )
    return (
        f"{first}\nThen, assuming it runs · {display(following)}\n"
        f"Only while Chatbook is open. {rules}",
        None if immediate else due,
        due <= now,
    )


def _schedules_refused(reader: Any) -> str | None:
    """The Schedules refusal copy when its store was refused at start (TASK-47540)."""
    text = getattr(
        getattr(reader, "app_instance", None), "storage_unavailable_text", None
    )
    result = text("Schedules") if callable(text) else None
    return result if isinstance(result, str) else None


class BriefingScheduleDialog(SafeModalDismissMixin, ModalScreen[None]):
    """Keep edits local until one reviewed Start, Save or Turn off action."""

    SAFE_MODAL_CONTENT = "#watchlists-schedule-dialog"
    BINDINGS = [("escape", "request_safe_cancel", "Back")]

    def __init__(
        self,
        screen: WatchlistsCollectionsScreen,
        db: Any,
        row: dict[str, Any],
        zones: list[str],
        device: str,
        *,
        turn_off: bool,
    ) -> None:
        super().__init__(id="watchlists-briefing-schedule")
        self.reader = screen
        self.db = db
        self.row = row
        self.wid = row["watchlist_id"]
        self.kind = "off" if turn_off else schedule_kind(row)
        self.zone = row["briefing_timezone"] or device
        self.zones = sorted(set(zones) | ({self.zone} if self.zone else set()))
        self.saving = False
        self.reviewed: tuple[dict[str, Any], datetime | None, bool] | None = None

    def compose(self) -> ComposeResult:
        seconds = self.row["briefing_cadence_seconds"] or 86400
        with Vertical(id="watchlists-schedule-dialog"):
            with VerticalScroll(id="watchlists-schedule-scroll"):
                yield Static(
                    "",
                    classes="dialog-title",
                    markup=False,
                    id="briefing-schedule-title",
                )
                yield Static("", markup=False, id="briefing-schedule-details")
                yield Static("Briefing schedule", classes="form-label")
                yield Select(
                    [
                        ("Off · On request only", "off"),
                        ("Daily at a local time", "daily_local"),
                        ("Rolling interval", "interval"),
                    ],
                    value=self.kind,
                    allow_blank=False,
                    compact=True,
                    id="briefing-schedule-kind",
                )
                with Vertical(id="briefing-schedule-daily"):
                    yield Static("Local time (HH:MM)", classes="form-label")
                    yield Input(
                        self.row["briefing_local_time"] or "08:00",
                        compact=True,
                        id="briefing-schedule-time",
                    )
                    yield Static(
                        "Time zone · open and type to search · stays fixed when you travel",
                        classes="form-label",
                    )
                    yield Select(
                        [(key, key) for key in self.zones],
                        value=self.zone or Select.NULL,
                        prompt="Choose an IANA time zone",
                        compact=True,
                        id="briefing-schedule-zone",
                    )
                with Vertical(id="briefing-schedule-rolling"):
                    yield Static(
                        "Elapsed time since the last attempt", classes="form-label"
                    )
                    yield Select(
                        [(interval_label(n), n) for n in _INTERVALS]
                        + [("Custom seconds", "custom")],
                        value=seconds if seconds in _INTERVALS else "custom",
                        allow_blank=False,
                        compact=True,
                        id="briefing-schedule-interval",
                    )
                    with Vertical(id="briefing-schedule-custom"):
                        yield Static(
                            "Whole seconds (3,600 to 2,678,400)", classes="form-label"
                        )
                        yield Input(
                            str(seconds), compact=True, id="briefing-schedule-seconds"
                        )
                yield Static("", markup=False, id="briefing-schedule-preview")
            yield Static("", markup=False, id="briefing-schedule-status")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Back", id="briefing-schedule-back")
                yield Button(
                    "Save schedule",
                    id="briefing-schedule-save",
                    variant="primary",
                    disabled=True,
                )

    def on_mount(self) -> None:
        self.query_one("#briefing-schedule-kind").focus()
        self._render_review()

    def _draft(self) -> dict[str, Any]:
        kind = self.query_one("#briefing-schedule-kind", Select).value
        if kind == "daily_local":
            zone = self.query_one("#briefing-schedule-zone", Select).value
            if not self.zones:
                raise ValueError(
                    "No time zones available. Install tzdata or choose an interval."
                )
            return {
                "cadence": kind,
                "timezone": zone if isinstance(zone, str) else "",
                "time_of_day": self.query_one("#briefing-schedule-time", Input).value,
            }
        if kind == "interval":
            seconds = self.query_one("#briefing-schedule-interval", Select).value
            if seconds == "custom":
                text = self.query_one("#briefing-schedule-seconds", Input).value
                if not text.isascii() or not text.isdecimal() or len(text) > 7:
                    raise ValueError("Enter whole seconds between 3,600 and 2,678,400.")
                seconds = int(text)
            if type(seconds) is not int or not _MIN_SECONDS <= seconds <= _MAX_SECONDS:
                raise ValueError(
                    "Enter 3,600 to 2,678,400 seconds. Back keeps the saved interval."
                )
            return {"cadence": seconds}
        return {"cadence": "off"}

    def _render_review(self, notice: str = "") -> None:
        if not self.is_mounted or self.saving:
            return
        row = self.row
        inputs = row["input_snapshot"]
        kind = self.query_one("#briefing-schedule-kind", Select).value
        self.query_one("#briefing-schedule-daily").display = kind == "daily_local"
        self.query_one("#briefing-schedule-rolling").display = kind == "interval"
        self.query_one("#briefing-schedule-custom").display = (
            self.query_one("#briefing-schedule-interval", Select).value == "custom"
        )
        self.query_one("#briefing-schedule-title", Static).update(
            f"{row['name']} · Schedule a text briefing"
        )
        self.query_one("#briefing-schedule-details", Static).update(_review_copy(row))
        button = self.query_one("#briefing-schedule-save", Button)
        self.reviewed = None
        label = (
            "Save schedule"
            if schedule_kind(row) != "off"
            else "Start briefing schedule"
        )
        blocked = ""
        try:
            draft = self._draft()
            preview, due, overdue = _attempts(row, draft, _now())
            if kind == "off":
                label = "Turn off briefing"
                if schedule_kind(row) == "off":
                    blocked = "Already off. Choose a schedule to preview it."
            elif not row["gate"]:
                blocked = "Scheduled briefings are off in Settings. Saved timing resumes when enabled."
            elif not row["provider_setup"].ready:
                blocked = "Choose a working provider and model in Settings."
            elif inputs.state in {"no_sources", "unchecked", "checks_failed"} or (
                self.reader._guided_briefing() and inputs.check_targets
            ):
                blocked = "Add and successfully check feeds before scheduling."
            else:
                if not row["running"]:
                    preview += "\n" + (
                        _schedules_refused(self.reader)
                        or "Scheduler stopped. Timing will be saved for when the scheduler runs."
                    )
                if inputs.state != "ready":
                    preview += (
                        "\n"
                        + {
                            "quiet": "No new items. Quiet attempts write no text. Wait for new arrivals.",
                            "partial": "Some feeds failed or are unchecked. Only collected items will be used.",
                            "needs_picks": "Queue items in Read before a briefing can be written.",
                        }[inputs.state]
                    )
                    label = "Schedule anyway"
            if not blocked:
                self.reviewed = draft, due, overdue
        except (ValueError, OverflowError) as exc:
            preview = ""
            blocked = (
                str(exc)
                if isinstance(exc, ValueError)
                else "Choose a shorter interval."
            )
        button.label = label
        button.disabled = self.reviewed is None
        self.query_one("#briefing-schedule-preview", Static).update(preview)
        self.query_one("#briefing-schedule-status", Static).update(
            " ".join(filter(None, (notice, blocked)))
        )

    def on_select_changed(self, event: Select.Changed) -> None:
        event.stop()
        self._render_review()

    def on_input_changed(self, event: Input.Changed) -> None:
        event.stop()
        self._render_review()

    async def _perform_safe_cancel(self, *, source: str) -> None:
        if not self.saving:
            await super()._perform_safe_cancel(source=source)

    async def confirm_quit(self) -> bool:
        """Stay while a save runs, as Escape and Back do (TASK-47810).

        Returns:
            refuse_quit_while_working's answer mid-save; else True, since an
            unsaved draft is discarded by Back without asking too.
        """
        if not self.saving:
            return True
        from ...Widgets.quit_while_working import refuse_quit_while_working

        return await refuse_quit_while_working(self, "The schedule is still saving.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self.saving:
            return
        if event.button.id == "briefing-schedule-back":
            self.dismiss_safe_once(None)
        elif event.button.id == "briefing-schedule-save" and self.reviewed:
            self.saving = True
            self.query_one("#watchlists-schedule-scroll").disabled = True
            # An earlier save's notice is about that save, not this one.
            self.query_one("#briefing-schedule-status", Static).update("")
            event.button.disabled = True
            self.run_worker(self._save(), group="briefing-schedule-save")

    async def _save(self) -> None:
        screen = self.reader
        notice = "Setup or timing changed. Review again before saving."
        saved = False
        try:
            async with screen._briefing_settings_write_lock:
                if (
                    not _current(screen, self.db, self.wid)
                    or self.app.screen is not self
                ):
                    notice = "Watchlist changed. Go back and reopen the schedule."
                    return
                draft = self._draft()
                db, wid, row, reviewed = self.db, self.wid, self.row, self.reviewed

                def review_guard(store: Any, instant: datetime) -> bool:
                    # Run on the command thread after BEGIN IMMEDIATE, so even a
                    # change while waiting for SQLite cannot escape confirmation.
                    if store is not db:
                        return False
                    current = _read_review(screen, store, wid)
                    _, due, overdue = _attempts(current, draft, instant)
                    return row == current and reviewed == (draft, due, overdue)

                args = dict(
                    draft,
                    collection_id=f"local:watchlist:{self.wid}",
                    expected_revision=row["briefing_schedule_revision"],
                )
                if type(args["cadence"]) is int:
                    args["cadence"] = briefing_cadence_argument(args["cadence"])
                service = screen.app_instance.watchlists_command_service
                raw = await asyncio.to_thread(
                    service.set_briefing_schedule, args, review_guard=review_guard
                )
                payload = json.loads(raw)
                if payload.get("status") == "conflict":
                    self.row = await run_db_off_loop(
                        self.db, _read_review, screen, self.db, self.wid
                    )
                    return
                if (
                    payload.get("status") == "feature_unavailable"
                    and payload.get("retryable") is False
                ):
                    # TASK-47540: Schedules was refused at start; say why. The
                    # status Static is markup=False, so the copy shows as is.
                    notice = str(payload.get("message", ""))
                    return
                if payload.get("status") != "ok":
                    notice = (
                        "Could not save the schedule. Review the draft and try again."
                    )
                    return
                if (
                    payload.get("collection_id") != args["collection_id"]
                    or "cadence_seconds" not in payload
                    or (
                        payload["cadence_seconds"] is not None
                        and type(payload["cadence_seconds"]) is not int
                    )
                ):
                    raise ValueError("Invalid schedule receipt")
            saved = True
        except Exception as exc:  # noqa: BLE001 - preserve the draft on command failure
            logger.warning(
                "Schedule save failed for {} ({})", self.wid, type(exc).__name__
            )
            notice = "Could not verify the schedule. Reload Briefings before retrying."
            return
        finally:
            self.saving = False
            from ...Widgets.quit_while_working import forget_quit_refusal

            forget_quit_refusal(self)  # the next save gets its own first refusal
            scroll = self.query_one_optional("#watchlists-schedule-scroll")
            # A saved dialog is closing (after Wait, if the quit question covers
            # it): re-reviewing the old row would show the failure line.
            if not saved and scroll is not None and self.is_attached:
                scroll.disabled = False
                self._render_review(notice)
        if _current(screen, self.db, self.wid):
            screen._show_saved_schedule(payload)
        # Ctrl+Q's question may cover the dialog now: close once it is on top.
        self.dismiss_safe_once_when_on_top(None)
