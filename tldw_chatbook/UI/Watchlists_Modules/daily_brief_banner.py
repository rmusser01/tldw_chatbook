"""Local Watchlists invitation. Only confirmed work outlives the banner."""

from __future__ import annotations

import asyncio
from typing import Any

from textual import on, work
from textual.app import ComposeResult
from textual.containers import Horizontal
from textual.widgets import Button, Static

from ...Widgets.confirmation_dialog import ConfirmationDialog

_RETRY = "Setup failed. Check Settings (F4) and try again."


class DailyBriefBanner(Horizontal):
    """Show the recurring commitment and keep failed starts recoverable."""

    def __init__(self, owner: Any) -> None:
        super().__init__(
            id="watchlists-daily-report-banner", classes="destination-filter-strip"
        )
        self.owner = owner
        self._reviewing = False

    def compose(self) -> ComposeResult:
        yield Static(
            "Daily model calls may cost money",
            id="watchlists-daily-report-banner-text",
            markup=False,
        )
        yield Button(
            "Use live example feeds…",
            compact=True,
            id="watchlists-daily-report-demo",
            tooltip="Review real RSS feeds, hourly checks and daily model costs.",
        )
        yield Button(
            "Dismiss",
            compact=True,
            id="watchlists-daily-report-banner-dismiss",
            tooltip="Hide this banner permanently.",
        )

    def _current(self) -> bool:
        return (
            self.is_attached
            and self.owner.runtime_backend == "local"
            and self.app.screen is self.owner
        )

    def _demo_service(self) -> Any:
        """The app's report demo service, built on its first read."""
        return getattr(self.owner.app_instance, "daily_report_demo_service", None)

    def _explain(self, message: str) -> None:
        self.query_one(Static).update(message)

    @on(Button.Pressed, "#watchlists-daily-report-demo")
    def review(self, event: Button.Pressed) -> None:
        event.stop()
        if self._reviewing or not self._current():
            return
        self._reviewing = True
        self._review_consent()

    @work(exclusive=True, group="review-example-feeds")
    async def _review_consent(self) -> None:
        from ...Subscriptions.daily_report_demo import resolve_demo_consent

        service = self._demo_service()
        db = self.owner._briefings_db()
        try:
            if service is None or db is None:
                self._explain("Local setup unavailable. Restart and try again.")
                return
            consent = await asyncio.to_thread(resolve_demo_consent, db)
            if not self._current():
                return
            if consent.existing:
                self.remove()
                return
            if not consent.available:
                self._explain(consent.lines[0])
                return
            accepted = await self.app.push_screen_wait(
                ConfirmationDialog(
                    title="Set up a daily brief?",
                    message="\n".join(consent.lines),
                    confirm_label="Set up and run",
                )
            )
            if not accepted or not self._current():
                return
            checked = await asyncio.to_thread(resolve_demo_consent, db)
            if not self._current():
                return
            if checked.existing:
                self.remove()
                self.owner._notify_watchlists(
                    "A schedule already exists. Review it in Briefings."
                )
                return
            if (
                checked != consent
                or self.owner._briefings_db() is not db
                or self._demo_service() is not service
            ):
                self._explain("Setup changed. Review the example feeds again.")
                return
            task = service.run_demo_detached(consent=consent)
            if task is None:
                self._explain("Setup is already running. Check Briefings.")
                return
            # This worker observes the service task. Leaving Watchlists must
            # never cancel seeding or the generation the user just approved.
            self._explain("Setting up your daily brief…")
            self.query_one("#watchlists-daily-report-demo", Button).disabled = True
            result = await asyncio.shield(task)
            if not self.is_attached or self.owner._briefings_db() is not db:
                return
            if result.get("watchlist_id") or result.get("status") in (
                "complete",
                "empty",
            ):
                self.owner._load_tree_data()
                self.remove()
            else:
                self._explain(_RETRY)
        except Exception:  # noqa: BLE001 - A broken service must not crash the screen or expose its response.
            if self.is_attached:
                self._explain(_RETRY)
        finally:
            self._reviewing = False
            if self.is_attached:
                button = self.query_one_optional(
                    "#watchlists-daily-report-demo", Button
                )
                if button is not None and button.disabled:
                    button.disabled = False
                    # Disabling the focused action moves focus to Dismiss.
                    # Keep a retry on Enter safe without taking focus back
                    # from someone who moved on while the service ran.
                    if self._current() and self.display and self.has_focus_within:
                        button.focus()
