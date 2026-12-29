"""Regression tests for the Logs rebuild (UX-032..UX-038).

Covers the diagnose-and-share loop: level/text filtering, pause/resume,
copy-visible vs copy-all, empty state, status line honesty, and the
structured record intake from the app's persistent handler.
"""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
from textual.app import ComposeResult

# Harness apps load the consolidated widget CSS the real app loads
# (TASK-15450); without it the widgets under test mount unstyled.
from Tests.UI.consolidated_css import ConsolidatedCSSApp
from textual.widgets import Input, RichLog

from tldw_chatbook.UI.Logs_Window import (
    FILTER_DEBOUNCE_SECONDS,
    MAX_RENDERED_LINES,
    LogsWindow,
    LogRecord,
    _passes_filter,
)
from tldw_chatbook.Utils.logs_service import LogsSessionBuffer, LogsViewService


def _records():
    return deque(
        [
            ("INFO", "app.boot", "2026-08-03 09:00:00 - app.boot - INFO - boot ok"),
            (
                "WARNING",
                "app.sync",
                "2026-08-03 09:01:00 - app.sync - WARNING - slow pull",
            ),
            (
                "ERROR",
                "app.tts",
                "2026-08-03 09:02:00 - app.tts - ERROR - voice failed",
            ),
        ],
        maxlen=10000,
    )


def _service_from_records(records: deque) -> LogsViewService:
    buf = LogsSessionBuffer(records=records, sequence=len(records))
    return LogsViewService(
        read_buffer_snapshot=buf.snapshot_records,
        read_all_lines=buf.snapshot_all_lines,
    )


class _LogsHarness(ConsolidatedCSSApp):
    def __init__(self):
        super().__init__()
        self.logs_window = LogsWindow(
            logs_service=_service_from_records(_records()), id="logs-window"
        )
        self._copied = ""

    def compose(self) -> ComposeResult:
        yield self.logs_window

    def copy_to_clipboard(self, text: str) -> None:
        self._copied = text


def test_passes_filter_level_and_text() -> None:
    error = LogRecord("ERROR", "mod", "boom")
    info = LogRecord("INFO", "mod", "fine")
    assert _passes_filter(error, "all", "")
    assert _passes_filter(error, "error", "")
    assert not _passes_filter(info, "error", "")
    assert _passes_filter(info, "info", "")
    assert _passes_filter(info, "all", "FIN")
    assert not _passes_filter(info, "all", "missing")


@pytest.mark.asyncio
async def test_loads_records_and_renders_all_by_default() -> None:
    app = _LogsHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.logs_window.load_from_app()
        await pilot.pause()
        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 3
        status = str(app.query_one("#logs-status-line").render())
        assert "Showing 3 of 3 lines" in status
        # Chip counts reflect the buffer.
        assert "1" in str(app.query_one("#logs-filter-error").label)


@pytest.mark.asyncio
async def test_level_chip_filters_view_and_copy_visible() -> None:
    app = _LogsHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        window = app.logs_window
        window.load_from_app()
        window._level_chip = "error"
        window._render_view()
        await pilot.pause()
        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 1
        assert "voice failed" in lines[0].text
        window._on_copy_visible()
        assert "voice failed" in app._copied
        assert "boot ok" not in app._copied


@pytest.mark.asyncio
async def test_text_filter_narrows_view() -> None:
    app = _LogsHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        window = app.logs_window
        window.load_from_app()
        app.query_one("#logs-filter-text", Input).value = "sync"
        # Debounced (task-15476): the view only re-renders once the filter
        # settles, not on every keystroke.
        await pilot.pause(FILTER_DEBOUNCE_SECONDS + 0.1)
        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 1
        assert "slow pull" in lines[0].text


@pytest.mark.asyncio
async def test_pause_buffers_new_records_and_resume_flushes() -> None:
    app = _LogsHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        window = app.logs_window
        window.load_from_app()
        window._paused = True
        window.append_record("INFO", "app.late", "late line while paused")
        await pilot.pause()
        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 3  # unchanged while paused
        status = str(app.query_one("#logs-status-line").render())
        assert "paused" in status and "1 new" in status
        window._paused = False
        window._pending_while_paused = 0
        window._render_view()
        await pilot.pause()
        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 4


@pytest.mark.asyncio
async def test_empty_state_shows_guidance() -> None:
    class EmptyWindow(LogsWindow):
        pass

    class EmptyHarness(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield LogsWindow(logs_service=LogsViewService())

    app = EmptyHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.query_one(LogsWindow).load_from_app()
        await pilot.pause()
        empty = app.query_one("#logs-empty-state")
        assert empty.display is True
        text = str(empty.render())
        assert "No log entries yet" in text
        # Describe the approved credential/PII-only log policy and its limits.
        assert "Copy visible logs" in text
        assert "Recognized credentials and PII are masked" in text
        assert "Diagnostic text remains readable" in text
        assert "Review logs before sharing" in text


# ---------------------------------------------------------------------------
# task-15476 AC #2: capped rendered slice + truncation disclosure.
# ---------------------------------------------------------------------------


def _many_matching_records(count: int) -> deque:
    """``count`` INFO records, oldest (lowest index) first -- mirrors the
    buffer's own append order, so ``line {count - 1}`` is the most recent."""
    return deque(
        (
            (
                "INFO",
                "app.bulk",
                f"2026-08-11 00:00:00 - app.bulk - INFO - line {i}",
            )
            for i in range(count)
        ),
        maxlen=10000,
    )


class _ManyRecordsHarness(ConsolidatedCSSApp):
    def __init__(self, count: int) -> None:
        super().__init__()
        self.logs_window = LogsWindow(
            logs_service=_service_from_records(_many_matching_records(count)),
            id="logs-window",
        )

    def compose(self) -> ComposeResult:
        yield self.logs_window


@pytest.mark.asyncio
async def test_a_filter_matching_more_than_the_cap_renders_only_the_most_recent_slice() -> (
    None
):
    """A render pass must clear+rewrite the RichLog with at most
    `MAX_RENDERED_LINES` lines, even when far more records match -- the
    defect this task fixes rewrote it with ALL matches, unbounded."""
    total = MAX_RENDERED_LINES + 50
    app = _ManyRecordsHarness(total)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.logs_window.load_from_app()
        await pilot.pause()

        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == MAX_RENDERED_LINES
        # The MOST RECENT matches are kept (highest indices -- the last
        # ones appended), not the oldest: the earliest 50 records (0..49)
        # are trimmed, leaving 50..1049 as the exact rendered window.
        first_kept_index = total - MAX_RENDERED_LINES
        assert lines[0].text.endswith(f"line {first_kept_index}")
        assert lines[-1].text.endswith(f"line {total - 1}")


@pytest.mark.asyncio
async def test_the_status_line_discloses_the_render_cap_truncation() -> None:
    """Honest accounting (task-15476 AC #2): when the cap trims output, the
    status line must say so, not just silently under-report."""
    total = MAX_RENDERED_LINES + 50
    app = _ManyRecordsHarness(total)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.logs_window.load_from_app()
        await pilot.pause()

        status = str(app.query_one("#logs-status-line").render())
        assert f"Showing {MAX_RENDERED_LINES} of {total} lines" in status
        assert f"filter matched {total}" in status
        assert f"showing most recent {MAX_RENDERED_LINES}" in status


@pytest.mark.asyncio
async def test_a_filter_within_the_cap_discloses_no_truncation() -> None:
    """Below the cap, the status line must not claim a truncation that
    didn't happen."""
    app = _ManyRecordsHarness(5)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.logs_window.load_from_app()
        await pilot.pause()

        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 5
        status = str(app.query_one("#logs-status-line").render())
        assert "Showing 5 of 5 lines" in status
        assert "filter matched" not in status


@pytest.mark.asyncio
async def test_next_error_jump_targets_only_rendered_rows_when_capped() -> None:
    """n/N error-jump indices must be computed against what's actually in
    the RichLog (the capped slice), not the full (larger) match set --
    otherwise a jump could target a row the widget never rendered."""
    total = MAX_RENDERED_LINES + 20
    app = _ManyRecordsHarness(total)
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        app.logs_window.load_from_app()
        await pilot.pause()

        # No ERROR/CRITICAL records were seeded -- the jump must find none
        # rather than raising or indexing past the rendered slice.
        assert app.logs_window._error_row_indices() == []


@pytest.mark.asyncio
async def test_remounting_two_windows_over_shared_bundle_service_preserves_filter_state() -> None:
    """Production bundle wiring: LogsWindow uses app.services.platform.logs_service
    and remounting a second window preserves durable host filter state."""
    from tldw_chatbook.Utils.logs_service import LogsViewService

    raw = tuple(_records())
    shared_service = LogsViewService(
        read_buffer_snapshot=lambda: (len(raw), raw),
        read_all_lines=lambda: tuple(msg for _lvl, _name, msg in raw),
        read_setting=lambda _s, _k, default=None: default,
        save_settings=lambda _u: None,
    )
    bundle_app = SimpleNamespace(
        services=SimpleNamespace(
            platform=SimpleNamespace(logs_service=shared_service)
        )
    )

    class _SharedHarness(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield LogsWindow(bundle_app, id="logs-win-1")

    app = _SharedHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        first = app.query_one("#logs-win-1", LogsWindow)
        assert first.service is shared_service
        first.load_from_app()
        await pilot.pause()

        first.action_level("error")
        first.query_one("#logs-filter-text", Input).value = "voice"
        await pilot.pause(FILTER_DEBOUNCE_SECONDS + 0.1)
        assert shared_service.level_chip == "error"
        assert shared_service.filter_text == "voice"

        await first.remove()
        second = LogsWindow(bundle_app, id="logs-win-2")
        await app.mount(second)
        assert second.service is shared_service
        second.load_from_app()
        await pilot.pause()

        assert second._level_chip == "error"
        assert second.query_one("#logs-filter-text", Input).value == "voice"
        lines = second.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 1
        assert "voice failed" in lines[0].text


@pytest.mark.asyncio
async def test_pause_when_empty_does_not_render_arriving_record() -> None:
    """Pausing an empty Logs view must hold incoming records until Resume."""

    class EmptyHarness(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield LogsWindow(logs_service=LogsViewService(), id="logs-window")

    app = EmptyHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        window = app.query_one("#logs-window", LogsWindow)
        window.load_from_app()
        window._set_paused(True)
        window.append_record("ERROR", "app.late", "2026-08-03 09:05:00 - app.late - ERROR - paused boom")
        await pilot.pause()

        assert len(app.query_one("#app-log-display", RichLog).lines) == 0
        status = str(app.query_one("#logs-status-line").render())
        assert "Showing 0 of 1 lines" in status
        assert "paused, 1 new" in status

        window._set_paused(False)
        await pilot.pause()
        lines = app.query_one("#app-log-display", RichLog).lines
        assert len(lines) == 1
        assert "paused boom" in lines[0].text


@pytest.mark.asyncio
async def test_overlapping_unmount_does_not_clobber_newer_window_filter_state() -> None:
    """If window 2 mounts while window 1 is tearing down, window 1 must not clobber window 2."""
    import asyncio

    writes: list[dict] = []
    started = asyncio.Event()
    release = asyncio.Event()
    loop = asyncio.get_running_loop()

    def slow_save(updates: dict) -> None:
        writes.append(dict(updates["logs"]))
        if len(writes) == 1:
            loop.call_soon_threadsafe(started.set)
            fut = asyncio.run_coroutine_threadsafe(release.wait(), loop)
            fut.result(timeout=5)

    shared_service = LogsViewService(
        read_setting=lambda _s, _k, default=None: default,
        save_settings=slow_save,
    )
    bundle_app = SimpleNamespace(
        services=SimpleNamespace(
            platform=SimpleNamespace(logs_service=shared_service)
        )
    )

    class _OverlapHarness(ConsolidatedCSSApp):
        def compose(self) -> ComposeResult:
            yield LogsWindow(bundle_app, id="logs-win-1")

    app = _OverlapHarness()
    async with app.run_test(size=(120, 36)) as pilot:
        await pilot.pause()
        first = app.query_one("#logs-win-1", LogsWindow)
        first.load_from_app()
        first._service.set_level_chip("error")
        first._service.mark_filter_dirty()
        first._flush_filter_state_after_debounce()
        await asyncio.wait_for(started.wait(), timeout=3)

        # Start unmounting first while its persist worker is still blocked.
        async def _remove_first() -> None:
            await first.remove()

        unmount_task = asyncio.create_task(_remove_first())
        await asyncio.sleep(0.02)

        # Mount window 2 and edit filter while window 1 is suspended in on_unmount.
        second = LogsWindow(bundle_app, id="logs-win-2")
        await app.mount(second)
        second.load_from_app()
        second._service.set_level_chip("warning")
        second._service.set_filter_text("newer")
        second._service.mark_filter_dirty()

        release.set()
        await unmount_task

        assert shared_service.level_chip == "warning"
        assert shared_service.filter_text == "newer"
        assert shared_service.filter_state_dirty is True
