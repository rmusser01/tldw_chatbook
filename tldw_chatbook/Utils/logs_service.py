"""App-free, Textual-free host service for the Logs destination (ADR-385 Rule 5 Step 1).

Owns Logs application state and behavior independently of any UI toolkit:
bounded record buffer, incremental per-level counts, mount seed/backfill
splicing, level/text/regex filtering with pattern caching, pause/pending
tracking, capped visible projection, honest status-line and header-health
accounting, rendered error-row navigation, Copy visible / Copy all payload
building, and batched config filter-state persistence.
"""

from __future__ import annotations

import re
import threading
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, NamedTuple

#: Bounded record buffer mirroring the persistent log handler's deque.
MAX_LOG_RECORDS = 10000

#: TASK-34966: newest records seeded synchronously at mount (paints within
#: one refresh regardless of session uptime); older backlog is rebuilt in
#: worker chunks of ``BACKFILL_CHUNK_RECORDS`` with yields between them.
MOUNT_SEED_RECORDS = 1000
BACKFILL_CHUNK_RECORDS = 2000

#: Debounce for the free-text filter input (task-15476).
FILTER_DEBOUNCE_SECONDS = 0.2

#: Debounce for persisting saved-filter state off the event loop (task-21124).
LOGS_FILTER_SAVE_DEBOUNCE_SECONDS = 0.6

#: Cap the rendered slice so a broad filter never floods a UI widget (task-15476).
MAX_RENDERED_LINES = 1000

#: Level chips are severity thresholds matching journalctl conventions.
LEVEL_FILTERS: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("all", "All", frozenset()),
    ("info", "Info+", frozenset({"INFO", "WARNING", "ERROR", "CRITICAL"})),
    ("warning", "Warnings+", frozenset({"WARNING", "ERROR", "CRITICAL"})),
    ("error", "Errors", frozenset({"ERROR", "CRITICAL"})),
)

VALID_LEVEL_CHIPS: frozenset[str] = frozenset(
    chip_id for chip_id, _label, _levels in LEVEL_FILTERS
)

_LEVEL_FILTER_MAP: dict[str, frozenset[str]] = {
    chip_id: levels for chip_id, _label, levels in LEVEL_FILTERS
}

#: Default filter chip on a fresh profile: hides DEBUG/TRACE chatter.
DEFAULT_LEVEL_CHIP = "info"

#: Error-severity level names counted for header health and n/N jump targets.
ERROR_LEVELS: frozenset[str] = frozenset({"ERROR", "CRITICAL"})


class LogRecord(NamedTuple):
    """One structured log entry for filtering and rendering."""

    level: str
    name: str
    message: str


@dataclass(frozen=True, slots=True)
class LogsViewSnapshot:
    """Complete read model any Logs UI (Textual or ratatui) needs to paint."""

    is_empty: bool
    rendered: tuple[LogRecord, ...]
    rendered_count: int
    visible_total: int
    total_buffered: int
    level_chip: str
    filter_text: str
    chip_counts: dict[str, int]
    paused: bool
    pending_while_paused: int
    status_line: str
    error_count: int
    header_status: str
    header_label: str


@dataclass(frozen=True, slots=True)
class LogsAppendOutcome:
    """Result of ingesting one live log record into :class:`LogsViewService`."""

    record: LogRecord
    was_empty: bool
    is_error_level: bool
    paused: bool
    matched_filter: bool


@dataclass(frozen=True, slots=True)
class LogsCopyPayload:
    """Clipboard payload and user-facing notice for Copy visible / Copy all."""

    ok: bool
    text: str
    count: int
    notice: str


def compile_filter_pattern(text: str) -> re.Pattern[str] | None:
    """Compile filter text as a case-insensitive regex; invalid regex falls back to None."""
    if not text:
        return None
    try:
        return re.compile(text, re.IGNORECASE)
    except re.error:
        return None


def passes_filter(
    record: LogRecord,
    level_chip: str,
    text: str,
    pattern: re.Pattern[str] | None = None,
) -> bool:
    """Return True when ``record`` matches the active level chip and text/regex filter."""
    levels = _LEVEL_FILTER_MAP.get(level_chip)
    if levels and record.level not in levels:
        return False
    if not text:
        return True
    if pattern is not None:
        return bool(pattern.search(record.message))
    return text.lower() in record.message.lower()


def display_message(record: LogRecord) -> str:
    """Return the compact display form: short time, tail module segments, level, message.

    The full prefixed line stays in ``record.message`` for copy actions;
    on screen, the message body is the part that must survive the right edge.
    """
    parts = record.message.split(" - ", 3)
    if len(parts) != 4:
        return record.message
    timestamp, name, level, message = parts
    time_part = timestamp[11:19] if len(timestamp) >= 19 else timestamp
    short_name = ".".join(name.split(".")[-2:])
    return f"{time_part} {short_name} {level} {message}"


def format_status_line(
    *,
    shown: int,
    total: int,
    visible_total: int,
    paused: bool,
    pending_while_paused: int,
    max_records: int = MAX_LOG_RECORDS,
) -> str:
    """Return honest accounting of shown, matched, capped, and paused log counts."""
    parts = [f"Showing {shown} of {total} lines"]
    if visible_total > shown:
        parts.append(
            f"(filter matched {visible_total}; showing most recent {shown})"
        )
    if total >= max_records:
        parts.append(f"(buffer keeps last {max_records:,})")
    if paused:
        parts.append(f"— paused, {pending_while_paused} new")
    return " ".join(parts)


def format_header_health(error_count: int) -> tuple[str, str]:
    """Return ``(status, label)`` for the Logs destination header health badge."""
    if error_count:
        return (
            "error",
            f"{error_count} error{'s' if error_count != 1 else ''} in buffer",
        )
    return ("ready", "Listening")


def rendered_line_count(record: LogRecord) -> int:
    """Return the exact number of lines ``RichLog(wrap=False).write`` emits for ``record``."""
    return display_message(record).count("\n") + 1


def error_row_indices(
    rendered: Sequence[LogRecord],
    line_counts: Sequence[int] | None = None,
) -> list[int]:
    """Return exact rendered y-line offsets of ERROR/CRITICAL records (task-15476)."""
    offsets: list[int] = []
    y = 0
    if line_counts is not None and len(line_counts) == len(rendered):
        for record, count in zip(rendered, line_counts, strict=True):
            if record.level in ERROR_LEVELS:
                offsets.append(y)
            y += count
        return offsets
    for record in rendered:
        if record.level in ERROR_LEVELS:
            offsets.append(y)
        y += rendered_line_count(record)
    return offsets


def next_error_row_index(
    rendered: Sequence[LogRecord],
    current_row: int,
    direction: int,
    line_counts: Sequence[int] | None = None,
) -> int | None:
    """Return the next (``direction > 0``) or previous error row with wrap-around."""
    indices = error_row_indices(rendered, line_counts=line_counts)
    if not indices:
        return None
    if direction > 0:
        return next((idx for idx in indices if idx > current_row), indices[0])
    return next(
        (idx for idx in reversed(indices) if idx < current_row), indices[-1]
    )


def _default_read_setting(section: str, key: str, default: Any = None) -> Any:
    from tldw_chatbook import config as config_module

    return config_module.get_cli_setting(section, key, default)


def _default_save_settings(updates: dict[str, Any]) -> Any:
    from tldw_chatbook import config as config_module

    return config_module.save_settings_to_cli_config(updates)


class LogsSessionBuffer:
    """App-free, thread-safe bounded buffer shared by logging and LogsViewService.

    Owns the lock, monotonic sequence counter, structured record deque, and
    redacted line deque without holding any reference to ``TldwCli`` or Textual.
    """

    def __init__(
        self,
        *,
        max_records: int = MAX_LOG_RECORDS,
        records: deque[tuple[str, str, str]] | None = None,
        lines: deque[str] | None = None,
        sequence: int = 0,
    ) -> None:
        self.lock = threading.Lock()
        self.records: deque[tuple[str, str, str]] = (
            records if records is not None else deque(maxlen=max_records)
        )
        self.lines: deque[str] = (
            lines if lines is not None else deque(maxlen=max_records)
        )
        self.sequence: int = int(sequence)

    def append_unlocked(self, level: str, name: str, message: str) -> int:
        """Append one redacted record while caller already holds ``self.lock``."""
        self.sequence += 1
        self.lines.append(message)
        self.records.append((level, name, message))
        return self.sequence

    def append(self, level: str, name: str, message: str) -> int:
        """Thread-safely append one redacted record and return its sequence number."""
        with self.lock:
            return self.append_unlocked(level, name, message)

    def snapshot_records(self) -> tuple[int, tuple[tuple[str, str, str], ...]]:
        """Return ``(sequence, records)`` atomically under ``self.lock``."""
        with self.lock:
            return self.sequence, tuple(self.records)

    def snapshot_all_lines(self) -> tuple[str, ...]:
        """Return all buffered redacted lines atomically under ``self.lock``."""
        with self.lock:
            return tuple(self.lines)

    def snapshot_report_tail(
        self, limit: int = 500
    ) -> tuple[int, int, tuple[tuple[str, str, str], ...]]:
        """Return the sequence watermark, buffer size, and immutable sanitized tail."""
        if type(limit) is not int or not 1 <= limit <= 500:
            raise ValueError("report log limit must be between 1 and 500")
        with self.lock:
            records = tuple(reversed(tuple(islice(reversed(self.records), limit))))
            return self.sequence, len(self.records), records


class LogsViewService:
    """App-free host service owning Logs filtering, buffer state, and persistence.

    Holds no reference to any Textual widget or ``TldwCli`` instance. All host
    interactions arrive via narrow callables (buffer readers and config IO).
    """

    def __init__(
        self,
        *,
        read_buffer_snapshot: (
            Callable[[], tuple[int, tuple[tuple[str, str, str], ...]]] | None
        ) = None,
        read_all_lines: Callable[[], Sequence[str]] | None = None,
        read_setting: Callable[[str, str, Any], Any] | None = None,
        save_settings: Callable[[dict[str, Any]], Any] | None = None,
        max_records: int = MAX_LOG_RECORDS,
        max_rendered_lines: int = MAX_RENDERED_LINES,
        mount_seed_records: int = MOUNT_SEED_RECORDS,
        backfill_chunk_records: int = BACKFILL_CHUNK_RECORDS,
    ) -> None:
        """Create a Logs view service.

        Args:
            read_buffer_snapshot: Narrow callable returning ``(seq, raw_records)``
                atomically from the persistent log buffer.
            read_all_lines: Narrow callable returning redacted lines for
                Copy all.
            read_setting: Config getter ``(section, key, default) -> value``;
                defaults to ``tldw_chatbook.config.get_cli_setting``.
            save_settings: Batched config writer ``({"logs": snapshot}) -> Any``;
                defaults to ``tldw_chatbook.config.save_settings_to_cli_config``.
            max_records: Bounded in-memory record capacity.
            max_rendered_lines: Maximum filtered lines included in a view snapshot.
            mount_seed_records: Maximum newest records seeded synchronously.
            backfill_chunk_records: Chunk size for async backfill reconstruction.
        """
        self._read_buffer_snapshot = read_buffer_snapshot
        self._read_all_lines = read_all_lines
        self._read_setting = read_setting or _default_read_setting
        self._save_settings = save_settings or _default_save_settings
        self.max_records = max_records
        self.max_rendered_lines = max_rendered_lines
        self.mount_seed_records = mount_seed_records
        self.backfill_chunk_records = backfill_chunk_records

        self.records: deque[LogRecord] = deque(maxlen=max_records)
        self.level_counts: Counter[str] = Counter()
        self.level_chip: str = DEFAULT_LEVEL_CHIP
        self.filter_text: str = ""
        self.paused: bool = False
        self.pending_while_paused: int = 0
        self.rendered_count: int = 0
        self.visible_total: int = 0
        self.last_rendered: list[LogRecord] = []
        self._last_rendered_line_counts: list[int] = []
        self._rendered_line_total: int = 0
        self.seeded_through: int = 0
        self.filter_state_dirty: bool = False
        self.persisted_filter_state: dict[str, str] | None = None
        self._compiled_pattern_cache: tuple[str, re.Pattern[str] | None] | None = None
        self._persist_lock = threading.Lock()
        self._attach_generation: int = 0

    @property
    def attach_generation(self) -> int:
        """Monotonic counter incremented each time a view attaches to this service."""
        return self._attach_generation

    def begin_attachment(self) -> int:
        """Advance and return the attachment generation for overlapping UI transitions."""
        self._attach_generation += 1
        return self._attach_generation

    def source_record_count(self) -> int | None:
        """Return the number of records in the bound source buffer, or None if unbound."""
        if self._read_buffer_snapshot is None:
            return None
        try:
            _seq, raw_records = self._read_buffer_snapshot()
        except Exception:  # noqa: BLE001 - diagnostic helper must never raise
            return None
        return len(raw_records)

    # ------------------------------------------------------------------
    # Config restore & batched persistence (UX-077, task-21124, TASK-21235)
    # ------------------------------------------------------------------
    def restore_saved_filter(self) -> dict[str, str]:
        """Restore saved level chip and filter text and establish persist baseline."""
        try:
            saved_chip = self._read_setting("logs", "last_level_chip", "all")
            if saved_chip in VALID_LEVEL_CHIPS:
                self.level_chip = saved_chip
            saved_text = self._read_setting("logs", "last_filter", "")
            self.filter_text = str(saved_text) if saved_text else ""
            self.persisted_filter_state = self.filter_state_snapshot()
        except Exception:  # noqa: BLE001 - config read must never block logs
            pass
        return self.filter_state_snapshot()

    def filter_state_snapshot(
        self, *, filter_text: str | None = None
    ) -> dict[str, str]:
        """Capture the persistable filter state dict, updating the text mirror if given."""
        if filter_text is not None:
            self.filter_text = filter_text
        return {
            "last_filter": self.filter_text,
            "last_level_chip": self.level_chip,
        }

    def mark_filter_dirty(self) -> None:
        """Unconditionally mark filter state dirty (TASK-21235 in-flight revert safety)."""
        self.filter_state_dirty = True

    def take_pending_persist_snapshot(
        self, *, filter_text: str | None = None
    ) -> dict[str, str] | None:
        """Clear dirty at snapshot time and return a snapshot only if it differs from disk."""
        snapshot = self.filter_state_snapshot(filter_text=filter_text)
        self.filter_state_dirty = False
        if snapshot == self.persisted_filter_state:
            return None
        return snapshot

    def write_filter_state(self, snapshot: dict[str, str]) -> bool:
        """Persist one pre-captured filter snapshot via a single batched config write.

        Safe to call from a worker thread: serialized by ``self._persist_lock``
        so out-of-order threads cannot regress ``persisted_filter_state``.
        """
        with self._persist_lock:
            try:
                self._save_settings({"logs": snapshot})
                self.persisted_filter_state = dict(snapshot)
                return True
            except Exception:  # noqa: BLE001 - config write must never break navigation
                return False

    # ------------------------------------------------------------------
    # Seeding, backfill & live intake (TASK-34966)
    # ------------------------------------------------------------------
    def reset_view_state(self) -> None:
        """Reset buffered view state before a fresh mount/session attach."""
        self.records.clear()
        self.level_counts.clear()
        self.level_chip = DEFAULT_LEVEL_CHIP
        self.filter_text = ""
        self.paused = False
        self.pending_while_paused = 0
        self.rendered_count = 0
        self.visible_total = 0
        self.last_rendered = []
        self._last_rendered_line_counts = []
        self._rendered_line_total = 0
        self.seeded_through = 0
        self.filter_state_dirty = False
        self.persisted_filter_state = None
        self._compiled_pattern_cache = None

    def seed_from_source(
        self, *, reset: bool = True
    ) -> tuple[tuple[tuple[str, str, str], ...], LogsViewSnapshot]:
        """Seed the newest slice synchronously from the source buffer reader.

        Always replaces ``self.records`` and ``self.level_counts`` from the
        source snapshot (never duplicating prior records). When ``reset=True``
        (default), also clears pause state.

        Returns:
            ``(backlog, snapshot)`` where ``backlog`` holds older raw tuples
            to be spliced in front via :meth:`prepend_backfill`.
        """
        self.records.clear()
        self.level_counts.clear()
        if reset:
            self.paused = False
            self.pending_while_paused = 0
        if self._read_buffer_snapshot is not None:
            seq, raw_records = self._read_buffer_snapshot()
        else:
            seq, raw_records = 0, ()
        self.seeded_through = seq
        if self.mount_seed_records > 0:
            backlog = raw_records[: -self.mount_seed_records]
            tail = raw_records[-self.mount_seed_records :]
        else:
            backlog = raw_records
            tail = ()
        for level, name, message in tail:
            self.records.append(LogRecord(level, name, message))
        self.level_counts = Counter(record.level for record in self.records)
        return backlog, self.compute_view_snapshot()

    def prepend_backfill(
        self, records: Iterable[LogRecord], *, filter_text: str | None = None
    ) -> LogsViewSnapshot:
        """Splice reconstructed older records in front of seeded/live records."""
        combined = list(records) + list(self.records)
        self.records.clear()
        self.records.extend(combined)
        self.level_counts = Counter(record.level for record in self.records)
        return self.compute_view_snapshot(filter_text=filter_text)

    def append_record(
        self,
        level: str,
        name: str,
        message: str,
        *,
        filter_text: str | None = None,
    ) -> LogsAppendOutcome:
        """Ingest one live log record, maintaining incremental counts and pause state."""
        effective = self.filter_text if filter_text is None else filter_text
        record = LogRecord(level, name, message)
        was_empty = not self.records
        if self.records.maxlen is not None and len(self.records) == self.records.maxlen:
            evicted = self.records[0]
            self.level_counts[evicted.level] -= 1
            if not self.paused and self.passes(evicted, filter_text=effective):
                self.visible_total = max(0, self.visible_total - 1)
        self.records.append(record)
        self.level_counts[record.level] += 1
        is_error_level = record.level in ERROR_LEVELS
        if self.paused:
            self.pending_while_paused += 1
            return LogsAppendOutcome(
                record=record,
                was_empty=was_empty,
                is_error_level=is_error_level,
                paused=True,
                matched_filter=False,
            )
        matched = self.passes(record, filter_text=effective)
        if matched:
            self.visible_total += 1
            self._record_rendered_entry(record, rendered_line_count(record))
            while len(self.last_rendered) > self.max_records:
                self.last_rendered.pop(0)
                if self._last_rendered_line_counts:
                    self._rendered_line_total = max(
                        0, self._rendered_line_total - self._last_rendered_line_counts.pop(0)
                    )
            self.rendered_count = len(self.last_rendered)
        return LogsAppendOutcome(
            record=record,
            was_empty=was_empty,
            is_error_level=is_error_level,
            paused=False,
            matched_filter=matched,
        )

    def _record_rendered_entry(self, record: LogRecord, line_count: int) -> None:
        """Track a rendered record and evict head lines in lockstep with RichLog(max_lines)."""
        self.last_rendered.append(record)
        self._last_rendered_line_counts.append(line_count)
        self._rendered_line_total += line_count
        overflow = self._rendered_line_total - self.max_rendered_lines
        while overflow > 0 and self.last_rendered:
            head_lines = self._last_rendered_line_counts[0]
            if head_lines <= overflow:
                self.last_rendered.pop(0)
                self._last_rendered_line_counts.pop(0)
                self._rendered_line_total -= head_lines
                overflow -= head_lines
            else:
                self._last_rendered_line_counts[0] = head_lines - overflow
                self._rendered_line_total -= overflow
                overflow = 0

    # ------------------------------------------------------------------
    # Filter & pause mutations
    # ------------------------------------------------------------------
    def set_level_chip(self, chip_id: str) -> bool:
        """Switch the active severity chip; returns True when the value changed."""
        if chip_id not in VALID_LEVEL_CHIPS or chip_id == self.level_chip:
            return False
        self.level_chip = chip_id
        return True

    def set_filter_text(self, text: str) -> None:
        """Update the mirrored free-text filter string."""
        self.filter_text = text

    def set_paused(self, paused: bool) -> bool:
        """Set pause state; clears pending counter when resuming."""
        self.paused = bool(paused)
        if not self.paused:
            self.pending_while_paused = 0
        return self.paused

    # ------------------------------------------------------------------
    # Filtering, projections & navigation
    # ------------------------------------------------------------------
    def compile_pattern(
        self, text: str | None = None
    ) -> re.Pattern[str] | None:
        """Compile and cache the regex for ``text`` (or current ``filter_text``)."""
        effective = self.filter_text if text is None else text
        cached = self._compiled_pattern_cache
        if cached is not None and cached[0] == effective:
            return cached[1]
        pattern = compile_filter_pattern(effective)
        self._compiled_pattern_cache = (effective, pattern)
        return pattern

    def passes(
        self, record: LogRecord, *, filter_text: str | None = None
    ) -> bool:
        """Return True when ``record`` passes the current level chip and text filter."""
        effective = self.filter_text if filter_text is None else filter_text
        return passes_filter(
            record, self.level_chip, effective, self.compile_pattern(effective)
        )

    def visible_records(
        self, *, filter_text: str | None = None
    ) -> list[LogRecord]:
        """Return all buffered records matching the active level and text filters."""
        effective = self.filter_text if filter_text is None else filter_text
        pattern = self.compile_pattern(effective)
        return [
            record
            for record in self.records
            if passes_filter(record, self.level_chip, effective, pattern)
        ]

    def chip_counts(self) -> dict[str, int]:
        """Return O(distinct levels) threshold counts for each level filter chip."""
        counts: dict[str, int] = {"all": len(self.records)}
        for chip_id, _label, levels in LEVEL_FILTERS:
            if levels:
                counts[chip_id] = sum(
                    self.level_counts.get(level, 0) for level in levels
                )
        return counts

    def error_count(self) -> int:
        """Return total ERROR + CRITICAL records currently in the buffer."""
        return sum(self.level_counts.get(level, 0) for level in ERROR_LEVELS)

    def header_health(self) -> tuple[str, str]:
        """Return ``(status, label)`` for the Logs destination header."""
        return format_header_health(self.error_count())

    def status_line(self) -> str:
        """Return honest accounting for the current rendered/matched/buffered/paused state."""
        return format_status_line(
            shown=self.rendered_count,
            total=len(self.records),
            visible_total=self.visible_total,
            paused=self.paused,
            pending_while_paused=self.pending_while_paused,
            max_records=self.max_records,
        )

    def compute_view_snapshot(
        self, *, filter_text: str | None = None
    ) -> LogsViewSnapshot:
        """Compute the capped rendered projection and update tracked render counts."""
        effective = self.filter_text if filter_text is None else filter_text
        if not self.records:
            self.rendered_count = 0
            self.visible_total = 0
            self.last_rendered = []
            self._last_rendered_line_counts = []
            self._rendered_line_total = 0
        else:
            visible = self.visible_records(filter_text=effective)
            capped = (
                visible[-self.max_rendered_lines :]
                if len(visible) > self.max_rendered_lines
                else visible
            )
            self.last_rendered = []
            self._last_rendered_line_counts = []
            self._rendered_line_total = 0
            for record in capped:
                self._record_rendered_entry(record, rendered_line_count(record))
            self.rendered_count = len(self.last_rendered)
            self.visible_total = len(visible)
        errors = self.error_count()
        header_status, header_label = format_header_health(errors)
        return LogsViewSnapshot(
            is_empty=not self.records,
            rendered=tuple(self.last_rendered),
            rendered_count=self.rendered_count,
            visible_total=self.visible_total,
            total_buffered=len(self.records),
            level_chip=self.level_chip,
            filter_text=effective,
            chip_counts=self.chip_counts(),
            paused=self.paused,
            pending_while_paused=self.pending_while_paused,
            status_line=self.status_line(),
            error_count=errors,
            header_status=header_status,
            header_label=header_label,
        )

    def error_row_indices(self) -> list[int]:
        """Return exact ERROR/CRITICAL y-line offsets within ``last_rendered`` (n/N targets)."""
        return error_row_indices(
            self.last_rendered, line_counts=self._last_rendered_line_counts
        )

    def jump_to_error(self, current_row: int, direction: int) -> int | None:
        """Return the target rendered y-line for next/previous error jump, or None."""
        return next_error_row_index(
            self.last_rendered,
            current_row,
            direction,
            line_counts=self._last_rendered_line_counts,
        )

    # ------------------------------------------------------------------
    # Copy payloads (TASK-19555)
    # ------------------------------------------------------------------
    def build_copy_visible(
        self, *, filter_text: str | None = None
    ) -> LogsCopyPayload:
        """Build the Copy visible logs payload from all currently matching records."""
        records = self.visible_records(filter_text=filter_text)
        if not records:
            return LogsCopyPayload(
                ok=False,
                text="",
                count=0,
                notice="Nothing to copy — no log lines match the current filter.",
            )
        return LogsCopyPayload(
            ok=True,
            text="\n".join(record.message for record in records),
            count=len(records),
            notice=(
                f"Copied {len(records)} visible log lines. "
                "Recognized credentials and PII are masked."
            ),
        )

    def build_copy_all(self) -> LogsCopyPayload:
        """Build the Copy all (redacted) payload from the persistent session buffer."""
        lines = tuple(self._read_all_lines()) if self._read_all_lines is not None else ()
        if not lines:
            return LogsCopyPayload(
                ok=False,
                text="",
                count=0,
                notice="Log is empty, nothing to copy.",
            )
        return LogsCopyPayload(
            ok=True,
            text="\n".join(lines),
            count=len(lines),
            notice=(
                f"Copied {len(lines)} log entries. "
                "Recognized credentials and PII are masked."
            ),
        )


def ensure_owner_logs_session_buffer(owner: Any) -> LogsSessionBuffer:
    """Create or return the app-free session log buffer bound to ``owner``."""
    try:
        buf = owner._logs_session_buffer
    except AttributeError:
        buf = None
    if not isinstance(buf, LogsSessionBuffer):
        try:
            existing_records = owner._log_records
        except AttributeError:
            existing_records = None
        try:
            existing_lines = owner._log_buffer
        except AttributeError:
            existing_lines = None
        buf = LogsSessionBuffer(records=existing_records, lines=existing_lines)
        owner._logs_session_buffer = buf
        owner._log_buffer = buf.lines
        owner._log_records = buf.records
        owner._log_records_lock = buf.lock
        owner._log_records_seq = buf.sequence
    return buf
