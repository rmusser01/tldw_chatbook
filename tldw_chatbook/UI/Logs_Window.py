# Logs_Window.py
# Description: Logs destination UI — diagnose-and-share loop.
#
# The user journey this screen serves: something misbehaves -> the user
# comes here -> filters to the relevant lines -> copies them -> shares
# them when asking for help. Layout rule: nothing ever occludes log
# content; the copy actions live in their own bottom bar.
#
# Application logic (filtering, record buffer, counts, seeding/backfill
# splicing, pause/pending counts, status/header projections, error-row
# navigation, copy payloads, and batched config persistence) lives in
# ``tldw_chatbook.Utils.logs_service.LogsViewService`` (ADR-385 Rule 5 Step 1).
#
# Imports
import asyncio
import re
from collections import Counter, deque
from collections.abc import Callable
from typing import TYPE_CHECKING

#
# 3rd-Party Imports
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, HorizontalScroll
from textual.timer import Timer
from textual.widgets import Button, Input, RichLog, Static
from rich.text import Text

from ..Utils.logs_service import (
    BACKFILL_CHUNK_RECORDS as _BACKFILL_CHUNK_RECORDS,
    FILTER_DEBOUNCE_SECONDS,
    LEVEL_FILTERS as _LEVEL_FILTERS,
    LOGS_FILTER_SAVE_DEBOUNCE_SECONDS,
    MAX_LOG_RECORDS,
    MAX_RENDERED_LINES,
    MOUNT_SEED_RECORDS as _MOUNT_SEED_RECORDS,
    LogRecord,
    LogsViewService,
    LogsViewSnapshot,
    build_buffer_readers,
    display_message as _display_message,
    passes_filter as _passes_filter,
)

if TYPE_CHECKING:
    from ..app import TldwCli

__all__ = [
    "FILTER_DEBOUNCE_SECONDS",
    "LOGS_FILTER_SAVE_DEBOUNCE_SECONDS",
    "MAX_LOG_RECORDS",
    "MAX_RENDERED_LINES",
    "LogRecord",
    "LogsWindow",
    "_BACKFILL_CHUNK_RECORDS",
    "_LEVEL_FILTERS",
    "_MOUNT_SEED_RECORDS",
    "_display_message",
    "_passes_filter",
]


def _styled_line(record: LogRecord) -> Text:
    """Style a log line by level; the level word stays in the text itself,
    so color is a redundant scanner cue, never the only carrier (UX-075).
    Bright variants keep ERROR/WARNING legible on dark themes."""
    if record.level in ("ERROR", "CRITICAL"):
        return Text(_display_message(record), style="bold bright_red")
    if record.level == "WARNING":
        return Text(_display_message(record), style="bright_yellow")
    return Text(_display_message(record))


def _resolve_logs_service(
    app_instance: "TldwCli | None",
    logs_service: LogsViewService | None,
) -> LogsViewService:
    """Prefer an explicit service, then ``app.services.platform.logs_service``, else local readers."""
    if logs_service is not None:
        return logs_service
    if app_instance is not None:
        try:
            service = app_instance.services.platform.logs_service
        except AttributeError:
            service = None
        if isinstance(service, LogsViewService):
            return service
        read_snapshot, read_all = build_buffer_readers(app_instance)
        return LogsViewService(
            read_buffer_snapshot=read_snapshot,
            read_all_lines=read_all,
        )
    return LogsViewService()


class LogsWindow(Container):
    """Logs destination: filter bar, log view, status line, action bar."""

    BUNDLED_CSS = """
    LogsWindow {
        layout: vertical;
    }
    #app-log-display {
        height: 1fr;
    }
    #logs-empty-state {
        display: none;
    }
    """

    # htop/less-style single letters (ADR-299). Printable keys are consumed
    # first by the focused filter Input, so they are safe everywhere else.
    BINDINGS = [
        Binding("/", "focus_filter", "Filter", show=False),
        Binding("p", "toggle_pause", "Pause", show=False),
        Binding("1", "level('all')", "All", show=False),
        Binding("2", "level('info')", "Info+", show=False),
        Binding("3", "level('warning')", "Warnings+", show=False),
        Binding("4", "level('error')", "Errors", show=False),
        Binding("n", "next_error", "Next error", show=False),
        Binding("N", "prev_error", "Previous error", show=False),
        Binding("y", "copy_visible", "Copy visible", show=False),
    ]

    #: Footer hint context for the Logs screen (registered by LogsScreen).
    LOGS_SHORTCUTS: tuple[tuple[str, str], ...] = (
        ("/", "filter"),
        ("1-4", "level"),
        ("p", "pause"),
        ("n", "next error"),
        ("y", "copy"),
    )

    def __init__(
        self,
        app_instance: "TldwCli | None" = None,
        *,
        logs_service: LogsViewService | None = None,
        on_report_bug: Callable[[], None] | None = None,
        **kwargs,
    ):
        """Create the Logs window.

        Args:
            app_instance: The running TldwCli app (or lightweight test double).
            logs_service: Optional app-free :class:`LogsViewService` to drive.
            on_report_bug: Optional callback invoked by the Report a bug button.
            **kwargs: Forwarded to ``Container`` (id, classes, …).
        """
        super().__init__(**kwargs)
        self.app_instance = app_instance
        self._service: LogsViewService = _resolve_logs_service(
            app_instance, logs_service
        )
        self._on_report_bug = on_report_bug
        self._loaded_from_app = False
        self._filter_debounce_timer: Timer | None = None
        self._filter_save_timer: Timer | None = None
        self._filter_persist_worker = None

    # ------------------------------------------------------------------
    # Compatibility delegates to LogsViewService state
    # ------------------------------------------------------------------
    @property
    def service(self) -> LogsViewService:
        """The app-free host service backing this Logs window."""
        return self._service

    @property
    def _records(self) -> deque[LogRecord]:
        return self._service.records

    @property
    def _level_counts(self) -> Counter[str]:
        return self._service.level_counts

    @_level_counts.setter
    def _level_counts(self, value: Counter[str]) -> None:
        self._service.level_counts = value

    @property
    def _level_chip(self) -> str:
        return self._service.level_chip

    @_level_chip.setter
    def _level_chip(self, value: str) -> None:
        self._service.level_chip = value

    @property
    def _paused(self) -> bool:
        return self._service.paused

    @_paused.setter
    def _paused(self, value: bool) -> None:
        self._service.paused = value

    @property
    def _pending_while_paused(self) -> int:
        return self._service.pending_while_paused

    @_pending_while_paused.setter
    def _pending_while_paused(self, value: int) -> None:
        self._service.pending_while_paused = value

    @property
    def _rendered_count(self) -> int:
        return self._service.rendered_count

    @_rendered_count.setter
    def _rendered_count(self, value: int) -> None:
        self._service.rendered_count = value

    @property
    def _seeded_through(self) -> int:
        return self._service.seeded_through

    @_seeded_through.setter
    def _seeded_through(self, value: int) -> None:
        self._service.seeded_through = value

    @property
    def _visible_total(self) -> int:
        return self._service.visible_total

    @_visible_total.setter
    def _visible_total(self, value: int) -> None:
        self._service.visible_total = value

    @property
    def _last_rendered(self) -> list[LogRecord]:
        return self._service.last_rendered

    @_last_rendered.setter
    def _last_rendered(self, value: list[LogRecord]) -> None:
        self._service.last_rendered = value

    @property
    def _filter_text(self) -> str:
        return self._service.filter_text

    @_filter_text.setter
    def _filter_text(self, value: str) -> None:
        self._service.filter_text = value

    @property
    def _filter_state_dirty(self) -> bool:
        return self._service.filter_state_dirty

    @_filter_state_dirty.setter
    def _filter_state_dirty(self, value: bool) -> None:
        self._service.filter_state_dirty = value

    @property
    def _persisted_filter_state(self) -> dict[str, str] | None:
        return self._service.persisted_filter_state

    @_persisted_filter_state.setter
    def _persisted_filter_state(self, value: dict[str, str] | None) -> None:
        self._service.persisted_filter_state = value

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Horizontal(id="logs-filter-bar"):
            for chip_id, label, _levels in _LEVEL_FILTERS:
                yield Button(
                    label,
                    id=f"logs-filter-{chip_id}",
                    classes="logs-filter-chip"
                    + (" is-active" if chip_id == "info" else ""),
                )
            yield Input(placeholder="Filter logs (regex ok)…", id="logs-filter-text")
            yield Button("Pause", id="logs-pause")
        # TASK-19555: describe the approved credential/PII-only redaction policy
        # and point at Copy visible logs so users share only what they review.
        yield Static(
            "No log entries yet.\n"
            "Something not working? Reproduce the problem, filter to the "
            "lines that matter, then use Copy visible logs — you share "
            "exactly what you can see.\n"
            "Recognized credentials and PII are masked in the view and both "
            "copy actions. Diagnostic text remains readable. Review logs "
            "before sharing; automatic recognition cannot identify every "
            "personal detail.",
            id="logs-empty-state",
        )
        yield RichLog(
            id="app-log-display",
            wrap=False,
            highlight=True,
            markup=False,  # Prevent log messages from being interpreted as markup
            auto_scroll=True,
            max_lines=MAX_RENDERED_LINES,
        )
        yield Static("", id="logs-status-line")
        with HorizontalScroll(id="logs-action-bar"):
            yield Button(
                "Copy visible logs",
                id="copy-visible-logs-button",
                classes="logs-action-button",
                variant="primary",
            )
            yield Button(
                "Copy all (redacted)",
                id="copy-logs-button",
                classes="logs-action-button",
            )
            yield Button("Report a bug…", id="report-bug-button", classes="logs-action-button")

    # ------------------------------------------------------------------
    # Data intake
    # ------------------------------------------------------------------
    def _current_filter_text(self) -> str:
        """Read the live filter Input value, falling back to the service mirror."""
        try:
            text = self.query_one("#logs-filter-text", Input).value
            self._service.set_filter_text(text)
            return text
        except Exception:  # noqa: BLE001 - teardown or unmounted input
            return self._service.filter_text

    def load_from_app(self) -> None:
        """Seed the local record buffer from the host's persistent records."""
        if self._loaded_from_app:
            return
        self._loaded_from_app = True
        self._service.reset_view_state()
        restored = self._service.restore_saved_filter()
        if restored["last_filter"]:
            try:
                self.query_one("#logs-filter-text", Input).value = restored["last_filter"]
            except Exception:  # noqa: BLE001
                pass
        backlog, snapshot = self._service.seed_from_source()
        self._apply_snapshot(snapshot)
        if backlog:
            self.run_worker(
                self._backfill_records(backlog),
                group="logs-mount-backfill",
                exclusive=True,
                exit_on_error=False,
            )

    async def _backfill_records(self, backlog: tuple[tuple, ...]) -> None:
        """Reconstruct older buffered records off the mount path (TASK-34966)."""
        pending: list[LogRecord] = []
        chunk = self._service.backfill_chunk_records
        for index in range(0, len(backlog), chunk):
            pending.extend(
                LogRecord(level, name, message)
                for level, name, message in backlog[index : index + chunk]
            )
            await asyncio.sleep(0)  # yield: keep the message pump responsive
        if not self.is_mounted:
            return
        snapshot = self._service.prepend_backfill(
            pending, filter_text=self._current_filter_text()
        )
        self._apply_snapshot(snapshot)

    def _filter_state_snapshot(self) -> dict[str, str]:
        """Capture the persistable filter state on the event-loop thread."""
        try:
            text: str | None = self.query_one("#logs-filter-text", Input).value
        except Exception:  # noqa: BLE001 - teardown: mirror keeps last value
            text = None
        return self._service.filter_state_snapshot(filter_text=text)

    def _write_filter_state(self, snapshot: dict[str, str]) -> None:
        """Persist a pre-captured filter snapshot with ONE atomic write."""
        self._service.write_filter_state(snapshot)

    def save_filter_state(self) -> None:
        """Persist the current filter text and level chip (UX-077), now."""
        self._write_filter_state(self._filter_state_snapshot())

    def _persist_filter_state(self) -> None:
        """Schedule a debounced, batched, off-loop filter-state save (TASK-21124/21235)."""
        self._service.mark_filter_dirty()
        if self._filter_save_timer is not None:
            self._filter_save_timer.stop()
        self._filter_save_timer = self.set_timer(
            LOGS_FILTER_SAVE_DEBOUNCE_SECONDS,
            self._flush_filter_state_after_debounce,
        )

    def _flush_filter_state_after_debounce(self) -> None:
        """Debounce timer callback: hand the actual write to a worker."""
        self._filter_save_timer = None
        self._filter_persist_worker = self.run_worker(
            self._persist_filter_state_off_loop(),
            exclusive=True,
            group="logs-filter-persist",
        )

    async def _persist_filter_state_off_loop(self) -> None:
        """Write the filter state on a worker thread, off the event loop."""
        try:
            text: str | None = self.query_one("#logs-filter-text", Input).value
        except Exception:  # noqa: BLE001 - teardown: mirror keeps last value
            text = None
        snapshot = self._service.take_pending_persist_snapshot(filter_text=text)
        if snapshot is None:
            return
        await asyncio.to_thread(self._write_filter_state, snapshot)

    async def on_unmount(self) -> None:
        """Flush any pending filter-state change when the screen is left."""
        if self._filter_save_timer is not None:
            self._filter_save_timer.stop()
            self._filter_save_timer = None
        worker = self._filter_persist_worker
        if worker is not None and not worker.is_finished:
            try:
                await worker.wait()
            except Exception:  # noqa: BLE001 - flush must never break teardown
                pass
        snapshot = self._filter_state_snapshot()
        if snapshot != self._service.persisted_filter_state:
            await asyncio.to_thread(self._write_filter_state, snapshot)
        self._service.filter_state_dirty = False

    def append_record(self, level: str, name: str, message: str) -> None:
        """Receive one live log record from the app's logging handler."""
        outcome = self._service.append_record(
            level, name, message, filter_text=self._current_filter_text()
        )
        if outcome.was_empty:
            self._render_view()
            return
        if outcome.is_error_level:
            self._update_header_chip()
        if outcome.paused:
            self._update_status_line()
            self._update_filter_chips()
            return
        if outcome.matched_filter:
            self.query_one("#app-log-display", RichLog).write(
                _styled_line(outcome.record)
            )
        self._update_status_line()
        self._update_filter_chips()

    # ------------------------------------------------------------------
    # Filtering & rendering
    # ------------------------------------------------------------------
    def _passes(self, record: LogRecord) -> bool:
        return self._service.passes(record, filter_text=self._current_filter_text())

    def _compile_pattern(self, text: str) -> "re.Pattern | None":
        return self._service.compile_pattern(text)

    def _visible_records(self) -> list[LogRecord]:
        return self._service.visible_records(filter_text=self._current_filter_text())

    def _render_view(self) -> None:
        """Re-render the log view from the service's capped projection."""
        snapshot = self._service.compute_view_snapshot(
            filter_text=self._current_filter_text()
        )
        self._apply_snapshot(snapshot)

    def _apply_snapshot(self, snapshot: LogsViewSnapshot) -> None:
        """Paint a precomputed :class:`LogsViewSnapshot` into the mounted widgets."""
        log_widget = self.query_one("#app-log-display", RichLog)
        empty_state = self.query_one("#logs-empty-state", Static)
        if snapshot.is_empty:
            empty_state.display = "block"
            log_widget.display = False
        else:
            empty_state.display = "none"
            log_widget.display = True
            log_widget.clear()
            for record in snapshot.rendered:
                log_widget.write(_styled_line(record))
            log_widget.scroll_end()
        self._update_status_line(snapshot.status_line)
        self._update_filter_chips(snapshot.chip_counts)
        self._update_header_chip((snapshot.header_status, snapshot.header_label))

    def _update_filter_chips(self, counts: dict[str, int] | None = None) -> None:
        """Refresh chip active states and per-level counts."""
        resolved = self._service.chip_counts() if counts is None else counts
        for chip_id, label, _levels in _LEVEL_FILTERS:
            chip = self.query_one(f"#logs-filter-{chip_id}", Button)
            count = resolved[chip_id]
            new_label = f"{label} ({count})" if count else label
            if str(chip.label) != new_label:
                chip.label = new_label
                # Textual 8.2.7 does not re-layout auto-width buttons on
                # label change; without this the grown label clips.
                chip.refresh(layout=True)
            chip.set_class(chip_id == self._service.level_chip, "is-active")

    def _update_status_line(self, status_text: str | None = None) -> None:
        """Honest accounting of what's shown, filtered, capped, and paused."""
        text = self._service.status_line() if status_text is None else status_text
        self.query_one("#logs-status-line", Static).update(text)

    def _update_header_chip(
        self, health: tuple[str, str] | None = None
    ) -> None:
        """Reflect buffer health in the screen's destination header chip."""
        try:
            from .Workbench.workbench_state import WorkbenchHeaderState
            from .Workbench.workbench_widgets import DestinationHeader

            header = self.screen.query_one(
                "#logs-destination-header", DestinationHeader
            )
        except Exception:  # noqa: BLE001 - header not mounted / no screen
            return
        status, label = self._service.header_health() if health is None else health
        header.sync_state(
            WorkbenchHeaderState(
                title="Logs",
                subtitle="Application logs and diagnostics.",
                status=status,
                status_label=label,
            )
        )

    # ------------------------------------------------------------------
    # Event handlers
    # ------------------------------------------------------------------
    @on(Button.Pressed, ".logs-filter-chip")
    def _on_filter_chip(self, event: Button.Pressed) -> None:
        chip_id = (event.button.id or "").replace("logs-filter-", "")
        if chip_id and self._service.set_level_chip(chip_id):
            self._render_view()
            self._persist_filter_state()

    @on(Input.Changed, "#logs-filter-text")
    def _on_filter_text_changed(self, event: Input.Changed) -> None:
        """Debounced (task-15476) filter-text re-render."""
        self._service.set_filter_text(event.value)
        if self._filter_debounce_timer is not None:
            self._filter_debounce_timer.stop()
        self._filter_debounce_timer = self.set_timer(
            FILTER_DEBOUNCE_SECONDS, self._apply_filter_text_debounced
        )

    def _apply_filter_text_debounced(self) -> None:
        self._filter_debounce_timer = None
        self._render_view()

    @on(Button.Pressed, "#logs-pause")
    def _on_pause_toggle(self, event: Button.Pressed) -> None:
        self._set_paused(not self._service.paused)

    def _set_paused(self, paused: bool) -> None:
        """Set the pause state and update the toggle button."""
        is_paused = self._service.set_paused(paused)
        button = self.query_one("#logs-pause", Button)
        new_label = "Resume" if is_paused else "Pause"
        if str(button.label) != new_label:
            button.label = new_label
            # Auto-width buttons do not re-layout on label change (Textual
            # 8.2.7); force it so "Resume" is not clipped to "Pause"'s width.
            button.refresh(layout=True)
        if not is_paused:
            self._render_view()
        else:
            self._update_status_line()

    @on(Button.Pressed, "#report-bug-button")
    def _report_bug(self, event: Button.Pressed) -> None:
        event.stop()
        if self._on_report_bug is not None:
            self._on_report_bug()
        elif self.app_instance is not None:
            self.app_instance.action_report_bug()

    @on(Button.Pressed, "#copy-visible-logs-button")
    def _on_copy_visible(self) -> None:
        """Copy the currently filtered/visible log lines to the clipboard."""
        payload = self._service.build_copy_visible(
            filter_text=self._current_filter_text()
        )
        if payload.ok:
            self.app.copy_to_clipboard(payload.text)
        self.app.notify(
            payload.notice,
            title="Clipboard",
            severity=payload.severity,
            timeout=payload.timeout,
        )

    @on(Button.Pressed, "#copy-logs-button")
    def _on_copy_all(self) -> None:
        """Copy the redacted session log to the clipboard."""
        payload = self._service.build_copy_all()
        if payload.ok:
            self.app.copy_to_clipboard(payload.text)
        self.app.notify(
            payload.notice,
            title="Clipboard",
            severity=payload.severity,
            timeout=payload.timeout,
        )

    # ------------------------------------------------------------------
    # Keyboard actions (see BINDINGS)
    # ------------------------------------------------------------------
    def action_focus_filter(self) -> None:
        """Focus the filter input (/ key)."""
        self.query_one("#logs-filter-text", Input).focus()

    def action_toggle_pause(self) -> None:
        """Toggle pause/resume (p key)."""
        self._set_paused(not self._service.paused)

    def action_level(self, chip_id: str) -> None:
        """Switch the level filter chip (1-4 keys)."""
        if self._service.set_level_chip(chip_id):
            self._render_view()

    def action_copy_visible(self) -> None:
        """Copy the visible lines (y key)."""
        self._on_copy_visible()

    def action_next_error(self) -> None:
        """Jump to the next error line (n key)."""
        self._jump_to_error(1)

    def action_prev_error(self) -> None:
        """Jump to the previous error line (N key)."""
        self._jump_to_error(-1)

    def _error_row_indices(self) -> list[int]:
        """Indices of error/critical records within the RENDERED view."""
        return self._service.error_row_indices()

    def _jump_to_error(self, direction: int) -> None:
        """Scroll to the next/previous error line (n / N keys)."""
        log_widget = self.query_one("#app-log-display", RichLog)
        current = int(log_widget.scroll_offset.y) if log_widget.scroll_offset else 0
        target = self._service.jump_to_error(current, direction)
        if target is None:
            self.app.notify("No errors in the current view.", severity="warning")
            return
        log_widget.scroll_to(y=target, animate=False)


#
# End of Logs_Window.py
#######################################################################################################################
