"""Textual-free unit tests for LogsViewService (ADR-385 Rule 5 Step 1, TASK-48349)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from tldw_chatbook.Logging_Config import LogsBufferHandler
from tldw_chatbook.Utils.logs_service import (
    DEFAULT_LEVEL_CHIP,
    LogRecord,
    LogsSessionBuffer,
    LogsViewService,
    display_message,
    error_row_indices,
    format_header_health,
    format_status_line,
    next_error_row_index,
    passes_filter,
)

pytestmark = pytest.mark.unit


def _sample_records() -> list[tuple[str, str, str]]:
    return [
        ("DEBUG", "tldw.chat.trace", "2026-12-23 09:00:00 - tldw.chat.trace - DEBUG - noise"),
        ("INFO", "tldw.app.boot", "2026-12-23 09:00:01 - tldw.app.boot - INFO - boot ok"),
        ("WARNING", "tldw.app.sync", "2026-12-23 09:00:02 - tldw.app.sync - WARNING - slow pull"),
        ("ERROR", "tldw.app.tts", "2026-12-23 09:00:03 - tldw.app.tts - ERROR - voice failed"),
        ("CRITICAL", "tldw.app.db", "2026-12-23 09:00:04 - tldw.app.db - CRITICAL - db locked"),
    ]


def test_display_message_compacts_timestamp_and_module_name() -> None:
    record = LogRecord(
        "ERROR",
        "tldw_chatbook.app.tts",
        "2026-12-23 09:02:15 - tldw_chatbook.app.tts - ERROR - voice failed - retry",
    )
    assert display_message(record) == "09:02:15 app.tts ERROR voice failed - retry"
    raw = LogRecord("INFO", "raw", "plain unformatted message")
    assert display_message(raw) == "plain unformatted message"


def test_passes_filter_thresholds_regex_and_invalid_regex_fallback() -> None:
    debug_rec = LogRecord("DEBUG", "m", "trace [bracket]")
    info_rec = LogRecord("INFO", "m", "boot ok")
    warn_rec = LogRecord("WARNING", "m", "slow pull")
    err_rec = LogRecord("ERROR", "m", "voice failed 42")

    assert passes_filter(debug_rec, "all", "")
    assert not passes_filter(debug_rec, "info", "")
    assert passes_filter(info_rec, "info", "")
    assert passes_filter(warn_rec, "info", "")
    assert passes_filter(err_rec, "warning", "")
    assert not passes_filter(warn_rec, "error", "")
    assert passes_filter(err_rec, "error", "")

    service = LogsViewService()
    regex = service.compile_pattern(r"failed\s+\d+")
    assert regex is not None
    # One-entry cache returns the exact same compiled object on repeated calls.
    assert service.compile_pattern(r"failed\s+\d+") is regex
    assert passes_filter(err_rec, "all", r"failed\s+\d+", regex)

    # Invalid regex degrades cleanly to case-insensitive substring matching.
    assert service.compile_pattern("[bracket") is None
    assert service.passes(debug_rec, filter_text="[BRACKET") is False  # default chip is info
    service.set_level_chip("all")
    assert service.passes(debug_rec, filter_text="[BRACKET") is True


def test_seed_backfill_and_live_append_preserve_order_and_eviction_counts() -> None:
    raw = tuple(("INFO", "app", f"line {i}") for i in range(15))
    lines = tuple(f"line {i}" for i in range(15))
    service = LogsViewService(
        read_buffer_snapshot=lambda: (15, raw),
        read_all_lines=lambda: lines,
        max_records=12,
        mount_seed_records=5,
        backfill_chunk_records=4,
    )
    service.set_level_chip("all")
    backlog, snapshot = service.seed_from_source()
    assert service.seeded_through == 15
    assert service.source_record_count() == 15
    assert len(backlog) == 10
    assert len(service.records) == 5
    assert [r.message for r in snapshot.rendered] == [f"line {i}" for i in range(10, 15)]

    # Live record arrives while backfill is pending.
    outcome = service.append_record("ERROR", "live", "live error")
    assert outcome.was_empty is False
    assert outcome.is_error_level is True
    assert outcome.matched_filter is True

    # Backfill splices in front; maxlen=12 evicts oldest from front.
    rebuilt = [LogRecord(lvl, name, msg) for lvl, name, msg in backlog]
    after = service.prepend_backfill(rebuilt)
    assert len(service.records) == 12
    assert service.records[0].message == "line 4"
    assert service.records[-2].message == "line 14"
    assert service.records[-1].message == "live error"
    assert after.error_count == 1
    assert after.chip_counts == {"all": 12, "info": 12, "warning": 1, "error": 1}

    # Evicting oldest record decrements its level count accurately.
    service.append_record("WARNING", "live", "warn 1")
    assert len(service.records) == 12
    assert service.records[0].message == "line 5"
    assert service.chip_counts() == {"all": 12, "info": 12, "warning": 2, "error": 1}


def test_pause_buffers_pending_count_and_resume_resets_and_renders() -> None:
    service = LogsViewService()
    service.set_level_chip("all")
    for lvl, name, msg in _sample_records():
        service.append_record(lvl, name, msg)
    snap = service.compute_view_snapshot()
    assert snap.rendered_count == 5

    service.set_paused(True)
    out = service.append_record("ERROR", "app.late", "late boom")
    assert out.paused is True
    assert out.is_error_level is True
    assert out.matched_filter is False
    assert service.pending_while_paused == 1
    assert "paused, 1 new" in service.status_line()
    assert service.header_health() == ("error", "3 errors in buffer")

    service.set_paused(False)
    assert service.pending_while_paused == 0
    resumed = service.compute_view_snapshot()
    assert resumed.rendered_count == 6
    assert "paused" not in resumed.status_line


def test_render_cap_status_disclosure_and_error_row_navigation() -> None:
    service = LogsViewService(max_records=100, max_rendered_lines=10)
    service.set_level_chip("all")
    for i in range(15):
        level = "ERROR" if i in (2, 7, 12) else "INFO"
        service.append_record(level, "app", f"line {i}")

    snap = service.compute_view_snapshot()
    assert snap.rendered_count == 10
    assert snap.visible_total == 15
    assert snap.rendered[0].message == "line 5"
    assert snap.rendered[-1].message == "line 14"
    assert "Showing 10 of 15 lines" in snap.status_line
    assert "(filter matched 15; showing most recent 10)" in snap.status_line

    # Error at index 2 was trimmed out; only lines 7 (row 2) and 12 (row 7) are rendered.
    assert error_row_indices(snap.rendered) == [2, 7]
    assert service.error_row_indices() == [2, 7]
    assert service.jump_to_error(0, 1) == 2
    assert service.jump_to_error(2, 1) == 7
    assert service.jump_to_error(7, 1) == 2  # wrap forward
    assert service.jump_to_error(2, -1) == 7  # wrap backward
    assert next_error_row_index([LogRecord("INFO", "a", "ok")], 0, 1) is None

    assert format_header_health(0) == ("ready", "Listening")
    assert format_header_health(1) == ("error", "1 error in buffer")
    assert format_header_health(2) == ("error", "2 errors in buffer")
    assert "(buffer keeps last 100)" in format_status_line(
        shown=10, total=100, visible_total=10, paused=False, pending_while_paused=0, max_records=100
    )


def test_copy_visible_and_copy_all_payloads() -> None:
    sample = tuple(_sample_records())
    service = LogsViewService(
        read_buffer_snapshot=lambda: (len(sample), sample),
        read_all_lines=lambda: ("raw 1", "raw 2"),
    )
    service.seed_from_source()
    service.set_level_chip("error")

    visible = service.build_copy_visible()
    assert visible.ok is True
    assert visible.count == 2
    assert "voice failed" in visible.text
    assert "db locked" in visible.text
    assert "boot ok" not in visible.text

    empty_visible = service.build_copy_visible(filter_text="no-such-match")
    assert empty_visible.ok is False
    assert empty_visible.text == ""

    copy_all = service.build_copy_all()
    assert copy_all.ok is True
    assert copy_all.count == 2
    assert copy_all.text == "raw 1\nraw 2"

    empty_all = LogsViewService().build_copy_all()
    assert empty_all.ok is False


def test_saved_filter_restore_noop_and_inflight_dirty_semantics() -> None:
    store: dict[str, str] = {"last_level_chip": "warning", "last_filter": "timeout"}
    writes: list[dict] = []

    def read_setting(section: str, key: str, default=None):
        assert section == "logs"
        return store.get(key, default)

    def save_settings(updates: dict):
        writes.append(updates)
        store.update(updates["logs"])

    service = LogsViewService(read_setting=read_setting, save_settings=save_settings)
    assert service.level_chip == DEFAULT_LEVEL_CHIP

    restored = service.restore_saved_filter()
    assert restored == {"last_filter": "timeout", "last_level_chip": "warning"}
    assert service.persisted_filter_state == restored

    # No-op when unchanged (click-away-and-back).
    service.set_level_chip("error")
    service.mark_filter_dirty()
    service.set_level_chip("warning")
    service.mark_filter_dirty()
    assert service.take_pending_persist_snapshot() is None
    assert service.filter_state_dirty is False
    assert writes == []

    # Real change captures snapshot, clears dirty at snapshot time (TASK-21235),
    # and advances baseline only once write completes.
    service.set_level_chip("error")
    service.mark_filter_dirty()
    snap1 = service.take_pending_persist_snapshot()
    assert snap1 == {"last_filter": "timeout", "last_level_chip": "error"}
    assert service.filter_state_dirty is False

    # Revert while snap1 is in flight: mark_filter_dirty re-dirties unconditionally.
    service.set_level_chip("warning")
    service.mark_filter_dirty()
    assert service.filter_state_dirty is True

    # snap1 finishes writing -> baseline becomes error.
    assert service.write_filter_state(snap1) is True
    assert writes == [{"logs": {"last_filter": "timeout", "last_level_chip": "error"}}]

    # Now taking pending snapshot for the revert sees warning != error and writes it!
    snap2 = service.take_pending_persist_snapshot()
    assert snap2 == {"last_filter": "timeout", "last_level_chip": "warning"}
    assert service.write_filter_state(snap2) is True
    assert store["last_level_chip"] == "warning"


    # Restoring an empty last_filter clears stale in-memory filter_text.
    store["last_filter"] = ""
    restored_empty = service.restore_saved_filter()
    assert service.filter_text == ""
    assert restored_empty == {"last_filter": "", "last_level_chip": "warning"}
    assert service.persisted_filter_state == restored_empty


def test_live_append_updates_last_rendered_visible_total_and_error_jumps() -> None:
    """Live append_record keeps last_rendered, visible_total, and n/N jumps accurate."""
    service = LogsViewService(max_records=5, max_rendered_lines=10)
    service.set_level_chip("info")

    # Empty start updates rendered_count/visible_total/last_rendered immediately.
    first = service.append_record("INFO", "app", "boot 1")
    assert first.was_empty is True
    assert first.matched_filter is True
    assert service.rendered_count == 1
    assert service.visible_total == 1
    assert len(service.last_rendered) == 1
    assert "Showing 1 of 1 lines" in service.status_line()

    # Live ERROR is immediately reachable by error_row_indices / jump_to_error.
    service.append_record("ERROR", "app", "boom live")
    assert service.error_row_indices() == [1]
    assert service.jump_to_error(0, 1) == 1

    # Evicting at maxlen keeps visible_total <= total and rendered_count <= max_records.
    for idx in range(6):
        service.append_record("INFO", "app", f"extra {idx}")
    assert len(service.records) == 5
    assert service.visible_total == 5
    assert service.rendered_count == 5
    assert len(service.last_rendered) == 5
    assert "Showing 5 of 5 lines" in service.status_line()


def test_seed_from_source_reset_false_replaces_records_without_duplicating() -> None:
    """seed_from_source(reset=False) never duplicates records and preserves pause state."""
    raw = (("INFO", "app", "line 1"), ("ERROR", "app", "line 2"))
    service = LogsViewService(
        read_buffer_snapshot=lambda: (2, raw),
        read_all_lines=lambda: ("line 1", "line 2"),
    )
    service.set_level_chip("all")
    service.seed_from_source(reset=True)
    service.set_paused(True)
    service.append_record("INFO", "app", "pending")
    assert service.pending_while_paused == 1

    _backlog, snap = service.seed_from_source(reset=False)
    assert len(service.records) == 2
    assert snap.total_buffered == 2
    assert service.paused is True
    assert service.pending_while_paused == 1


def test_session_buffer_handler_wiring_holds_no_app_and_preserves_filter_on_reseed() -> None:
    """ADR-250 / ADR-385 Step 1: LogsSessionBuffer decouples LogsViewService from app."""
    buf = LogsSessionBuffer()
    holder = SimpleNamespace(
        _logs_session_buffer=buf,
        _log_buffer=buf.lines,
        _log_records=buf.records,
        _log_records_lock=buf.lock,
        _log_records_seq=0,
    )
    handler = LogsBufferHandler(holder)
    service = LogsViewService(
        read_buffer_snapshot=buf.snapshot_records,
        read_all_lines=buf.snapshot_all_lines,
    )
    assert service.source_record_count() == 0

    record = logging.LogRecord(
        name="tldw.demo",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="boom",
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    assert service.source_record_count() == 1

    service.set_level_chip("error")
    service.set_filter_text("boom")
    service.persisted_filter_state = {"last_level_chip": "error", "last_filter": "boom"}

    backlog, snap = service.seed_from_source(reset=True)
    assert backlog == ()
    assert service.seeded_through == 1
    assert service.level_chip == "error"
    assert service.filter_text == "boom"
    assert service.persisted_filter_state == {"last_level_chip": "error", "last_filter": "boom"}
    assert snap.rendered_count == 1
    assert "boom" in service.build_copy_all().text

    assert "app" not in vars(service)
    assert "app_instance" not in vars(service)
    for value in vars(service).values():
        assert value is not holder
        owner = getattr(value, "__self__", None)
        assert owner is not holder
        if owner is not None and hasattr(owner, "__dict__"):
            assert holder not in vars(owner).values()


def test_multiline_error_row_indices_and_max_rendered_lines_eviction() -> None:
    """Multi-line records compute exact RichLog y-line offsets and evict head lines in lockstep."""
    service = LogsViewService(max_records=50, max_rendered_lines=6)
    service.append_record("INFO", "app", "line 1\nline 2\nline 3")
    service.append_record("ERROR", "app", "err 1\nerr detail")
    # 3 lines + 2 lines = 5 <= 6; ERROR starts at y=3.
    assert service.error_row_indices() == [3]
    assert service.jump_to_error(0, 1) == 3

    # Appending 3 more lines overflows 6 by 2, trimming 2 lines from the first record (leaving 1).
    service.append_record("INFO", "app", "tail 1\ntail 2\ntail 3")
    assert service.error_row_indices() == [1]
    assert service.jump_to_error(0, 1) == 1

