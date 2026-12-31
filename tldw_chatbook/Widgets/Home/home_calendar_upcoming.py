"""Compact Upcoming Calendar summary widget for the Home dashboard."""

from __future__ import annotations

from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, Static

from tldw_chatbook.Home.calendar_upcoming import (
    HomeCalendarUpcomingRow,
    HomeCalendarUpcomingState,
)
from tldw_chatbook.UI.Navigation.surface_swap_guard import finish_removal
from tldw_chatbook.Utils.prune_safe_select import is_retired
from tldw_chatbook.Widgets.recompose_capture_guard import RecomposeCaptureGuard

HOME_CALENDAR_OPEN_BUTTON_ID = "home-calendar-open-btn"
HOME_CALENDAR_ROW_PREFIX = "home-calendar-row-"

_DEFAULT_LOADING_STATE = HomeCalendarUpcomingState(
    status="loading",
    source_mode="local",
    rows=(),
    total_count=0,
    message="Loading upcoming calendar...",
)


def _format_heading(state: HomeCalendarUpcomingState) -> str:
    """Format the compact header line showing active source mode and counts."""
    source_label = "Server" if state.source_mode == "server" else "Local"
    base = f"Upcoming Calendar · {source_label}"
    if state.status == "ready" and state.rows:
        shown = len(state.rows)
        if state.total_count > shown:
            return f"{base} ({shown} of {state.total_count})"
        return f"{base} ({shown})"
    return base


class _HomeCalendarRowButton(Button):
    """Focusable single-line Calendar row button carrying its immutable row payload."""

    def __init__(
        self,
        label: Text,
        *,
        row_payload: HomeCalendarUpcomingRow,
        **kwargs: Any,
    ) -> None:
        super().__init__(label, **kwargs)
        self.row_payload = row_payload


class HomeCalendarUpcomingWidget(RecomposeCaptureGuard, Vertical):
    """Render upcoming Calendar items on Home with one-click navigation to F11 Calendar."""

    def __init__(
        self,
        state: HomeCalendarUpcomingState | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._state: HomeCalendarUpcomingState = state or _DEFAULT_LOADING_STATE
        self._sync_gen: int = 0

    @property
    def state(self) -> HomeCalendarUpcomingState:
        """Return the latest immutable upcoming-calendar snapshot."""
        return self._state

    @staticmethod
    def _build_row_button(
        index: int, row: HomeCalendarUpcomingRow
    ) -> _HomeCalendarRowButton:
        label = Text(f"{row.when_label}  [{row.badge_label}]  {row.title}")
        return _HomeCalendarRowButton(
            label,
            row_payload=row,
            id=f"{HOME_CALENDAR_ROW_PREFIX}{index}",
            classes="home-calendar-row",
            compact=True,
        )

    def _build_body_widgets(
        self, state: HomeCalendarUpcomingState
    ) -> list[Button | Static]:
        if state.status == "ready" and state.rows:
            return [
                self._build_row_button(idx, row)
                for idx, row in enumerate(state.rows)
            ]
        return [
            Static(
                state.message,
                id="home-calendar-status",
                classes="home-calendar-empty home-rail-empty-copy",
                markup=False,
            )
        ]

    def compose(self) -> ComposeResult:
        """Compose the compact header and upcoming-items body."""
        with Horizontal(classes="home-calendar-header"):
            yield Static(
                _format_heading(self._state),
                id="home-calendar-heading",
                classes="w-fill",
                markup=False,
            )
            yield Button(
                "Open Calendar",
                id=HOME_CALENDAR_OPEN_BUTTON_ID,
                classes="home-canvas-action",
                compact=True,
            )
        with Vertical(id="home-calendar-body"):
            yield from self._build_body_widgets(self._state)

    async def sync_state(self, state: HomeCalendarUpcomingState) -> None:
        """Reconcile header and body in place without recomposing HomeScreen."""
        if state == self._state:
            return
        self._sync_gen += 1
        sync_gen = self._sync_gen
        self._state = state
        if not self.is_mounted or is_retired(self):
            return
        self.query_one("#home-calendar-heading", Static).update(
            _format_heading(state),
            layout=False,
        )
        # Home's refresh worker is exclusive, so its next visit cancels this one.
        # Shielded: a cancel inside the removal also cancels the removed rows'
        # message pumps, and would leave the body blank with `_state` current.
        body = self.query_one("#home-calendar-body", Vertical)
        await finish_removal(self._replace_body(body, state, sync_gen))

    async def _replace_body(
        self, body: Vertical, state: HomeCalendarUpcomingState, sync_gen: int
    ) -> None:
        await body.remove_children()
        if not self.is_mounted or is_retired(self) or sync_gen != self._sync_gen:
            return
        await body.mount(*self._build_body_widgets(state))


__all__ = [
    "HOME_CALENDAR_OPEN_BUTTON_ID",
    "HOME_CALENDAR_ROW_PREFIX",
    "HomeCalendarUpcomingWidget",
]
