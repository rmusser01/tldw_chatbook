"""Rendered geometry regressions for ConsoleSessionSwitcherModal."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import pytest
from textual.containers import VerticalScroll
from textual.widgets import Button

from Tests.UI.consolidated_css import APP_STYLESHEETS, ConsolidatedCSSApp
from tldw_chatbook.Chat.console_switcher_state import (
    ActivityGroup,
    ConsoleSwitcherEntry,
)
from tldw_chatbook.Widgets.Console.console_session_switcher_modal import (
    ConsoleSessionSwitcherModal,
)

_CSS_DIR = Path(__file__).resolve().parents[2] / "tldw_chatbook/css"


def _active_entry(
    row_key: str,
    title: str,
    *,
    activity_state: str = "",
    group: ActivityGroup = ActivityGroup.NEW_RESULTS,
    section: str = ActivityGroup.NEW_RESULTS.value,
) -> ConsoleSwitcherEntry:
    return ConsoleSwitcherEntry(
        row_key=row_key,
        title=title,
        subtitle="Workspace 1 · 2m ago",
        native_session_id=row_key,
        conversation_id=None,
        scope_type="workspace",
        workspace_id="ws-1",
        is_active=False,
        section=section,
        state_label=activity_state.upper(),
        openable=True,
        group=group,
        activity_state=activity_state,
        workspace_label="Workspace 1",
    )


class _AppStyledSwitcherApp(ConsolidatedCSSApp):
    CSS_PATH: ClassVar[list[str]] = [str(path) for path in APP_STYLESHEETS]

    def __init__(self, entries: tuple[ConsoleSwitcherEntry, ...]) -> None:
        super().__init__()
        self._entries = entries

    async def on_mount(self) -> None:
        await self.push_screen(
            ConsoleSessionSwitcherModal(
                active_results=self._entries,
                profile_authority="profile-a",
                authority_token="runtime-a",
            )
        )


@pytest.mark.asyncio
async def test_errored_switcher_row_retains_visible_content_height() -> None:
    """Critical #2: bordered error rows must keep content_region.height >= 2."""
    entries = (
        _active_entry("session-failed", "Broken run", activity_state="failed"),
        _active_entry(
            "session-ok",
            "Healthy run",
            group=ActivityGroup.CURRENT,
            section=ActivityGroup.CURRENT.value,
        ),
    )
    app = _AppStyledSwitcherApp(entries)

    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        modal = app.screen
        results = modal.query_one("#console-switcher-results", VerticalScroll)
        buttons = list(modal.query(".console-switcher-result"))
        assert len(buttons) == 2

        error_row = next(
            button
            for button in buttons
            if button.has_class("console-switcher-result-error")
        )
        normal_row = next(
            button
            for button in buttons
            if not button.has_class("console-switcher-result-error")
        )

        assert isinstance(error_row, Button)
        assert error_row.region.height >= 4
        assert error_row.content_region.height >= 2
        assert normal_row.region.height == 2
        assert normal_row.content_region.height == 2
        assert error_row.region.bottom <= results.content_region.bottom


@pytest.mark.asyncio
async def test_single_errored_switcher_row_fits_results_viewport_with_source_css() -> (
    None
):
    """Ensure _console_panels.tcss + _sync_modal_max_height size a solo error row."""
    source_css = (
        (_CSS_DIR / "core/_variables.tcss").read_text(encoding="utf-8")
        + "\n"
        + (_CSS_DIR / "features/_console_panels.tcss").read_text(encoding="utf-8")
    )

    class _SourceCSSApp(ConsolidatedCSSApp):
        CSS = source_css

        async def on_mount(self) -> None:
            await self.push_screen(
                ConsoleSessionSwitcherModal(
                    active_results=(
                        _active_entry(
                            "session-error", "Failed migration", activity_state="error"
                        ),
                    ),
                    profile_authority="profile-a",
                    authority_token="runtime-a",
                )
            )

    app = _SourceCSSApp()
    async with app.run_test(size=(90, 30)) as pilot:
        await pilot.pause()
        modal = app.screen
        results = modal.query_one("#console-switcher-results", VerticalScroll)
        error_row = modal.query_one(".console-switcher-result-error", Button)

        assert error_row.region.height >= 4
        assert error_row.content_region.height >= 2
        assert results.region.height >= 5
        assert error_row.region.bottom <= results.content_region.bottom
