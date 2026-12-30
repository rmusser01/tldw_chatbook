"""Protocol surface, fixture reproducibility, and transport tests for Logs (ADR-385 Rule 5 Step 2)."""

from __future__ import annotations

import asyncio
import json
import struct
import threading
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlBroker,
    CanvasControlClient,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Logs.protocol import (
    FIXTURE_REQUEST_DEADLINE_MS,
    LOGS_PROTOCOL_SCHEMA_VERSION,
    MAX_LOGS_FILTER_TEXT_CHARS,
    LogsChangedEvent,
    LogsCommandRequest,
    LogsCommandResponse,
    LogsCopyView,
    LogsProtocolHandler,
    LogsSnapshotRequest,
    LogsSnapshotResponse,
    export_logs_protocol_fixtures,
)
from tldw_chatbook.Utils.logs_service import LogsCopyPayload, LogsViewService

FIXTURES_DIR = (
    Path(__file__).resolve().parents[1] / "fixtures" / "protocol" / "logs"
)


def _sample_records() -> tuple[tuple[str, str, str], ...]:
    return (
        ("DEBUG", "tldw.chat.trace", "2026-12-23 09:00:00 - tldw.chat.trace - DEBUG - trace"),
        ("INFO", "tldw.app.boot", "2026-12-23 09:00:01 - tldw.app.boot - INFO - boot ok"),
        ("WARNING", "tldw.app.sync", "2026-12-23 09:00:02 - tldw.app.sync - WARNING - slow pull"),
        ("ERROR", "tldw.app.tts", "2026-12-23 09:00:03 - tldw.app.tts - ERROR - voice failed"),
    )


@pytest.mark.unit
def test_logs_protocol_fixtures_reproduce_byte_for_byte_and_decode_cleanly() -> None:
    """Every committed fixture under Tests/fixtures/protocol/logs/ matches the exporter."""
    expected = export_logs_protocol_fixtures()
    assert FIXTURES_DIR.is_dir(), f"Missing fixture directory {FIXTURES_DIR}"
    assert (FIXTURES_DIR / "README.md").is_file(), "Missing Logs protocol fixture README.md"

    committed_names = sorted(path.name for path in FIXTURES_DIR.glob("*.json"))
    assert len(committed_names) == 28
    assert committed_names == sorted(expected.keys()), (
        "Committed Logs protocol fixtures drifted from export_logs_protocol_fixtures()"
    )

    model_by_type = {
        "logs.snapshot.request": LogsSnapshotRequest,
        "logs.snapshot.response": LogsSnapshotResponse,
        "logs.command.request": LogsCommandRequest,
        "logs.command.response": LogsCommandResponse,
        "logs.changed": LogsChangedEvent,
    }

    for filename, expected_data in sorted(expected.items()):
        raw_text = (FIXTURES_DIR / filename).read_text(encoding="utf-8")
        canonical = (
            json.dumps(expected_data, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n"
        )
        assert raw_text == canonical, (
            f"Fixture {filename} is out of date; regenerate via python -m tldw_chatbook.Logs.protocol"
        )
        loaded = json.loads(raw_text)
        if filename == "logs_invalid_commands.json":
            assert loaded["schema_version"] == LOGS_PROTOCOL_SCHEMA_VERSION
            assert len(loaded["cases"]) >= 6
            for case in loaded["cases"]:
                with pytest.raises(
                    ControlProtocolError, match=f"^{case['expected_error']}$"
                ):
                    LogsCommandRequest.from_payload(case["payload"])
            continue

        # Every positive fixture must round-trip cleanly through Canvas/control_protocol framing.
        compact_bytes = json.dumps(
            loaded, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        decoded = decode_control_frame(compact_bytes)
        assert decoded.version == CONTROL_PROTOCOL_VERSION
        reencoded = encode_control_frame(decoded)
        assert struct.unpack(">I", reencoded[:4])[0] == len(reencoded) - 4
        assert reencoded[4:] == compact_bytes

        if decoded.message_type.endswith(".request"):
            assert decoded.deadline_ms == FIXTURE_REQUEST_DEADLINE_MS
        else:
            assert decoded.deadline_ms is None

        if decoded.message_type == "control.error":
            assert filename == "logs_control_error_response.json"
            assert decoded.payload == {"code": "invalid_logs_action"}
            continue

        # And through its strongly-typed Python model.
        model_cls = model_by_type[decoded.message_type]
        typed = model_cls.from_control_message(decoded)
        assert typed.to_control_message(
            decoded.request_id, deadline_ms=decoded.deadline_ms
        ) == decoded


@pytest.mark.unit
def test_logs_protocol_handler_drives_service_without_textual_or_app() -> None:
    """Host handler executes every Logs command and persists filter state through narrow I/O."""
    records = _sample_records()
    saved_store: dict[str, str] = {"last_level_chip": "info", "last_filter": ""}
    writes: list[dict[str, Any]] = []
    bug_reports: list[bool] = []

    service = LogsViewService(
        read_buffer_snapshot=lambda: (len(records), records),
        read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
        read_setting=lambda _s, k, default=None: saved_store.get(k, default),
        save_settings=lambda updates: (
            writes.append(dict(updates["logs"])),
            saved_store.update(updates["logs"]),
        ),
    )
    handler = LogsProtocolHandler(
        service,
        on_report_bug=lambda: (bug_reports.append(True), True)[1],
    )
    assert handler.revision == 0

    # Initial reseed restores saved filter + seeds records.
    snap_msg = handler.handle_message(
        LogsSnapshotRequest(reseed=True).to_control_message("req-1")
    )
    snap = LogsSnapshotResponse.from_control_message(snap_msg)
    assert snap.revision == 1
    assert snap.seeded_through == 4
    assert snap.total_buffered == 4
    assert snap.rendered_count == 3  # default saved chip "info" hides DEBUG
    assert snap.level_chip == "info"
    assert snap.error_row_indices == (2,)
    assert snap.rendered[2].display == "09:00:03 app.tts ERROR voice failed"

    # set_level persists by default.
    lvl_resp = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="set_level", level_chip="error").to_control_message(
                "req-2"
            )
        )
    )
    assert lvl_resp.accepted is True
    assert lvl_resp.persisted is True
    assert lvl_resp.snapshot is not None
    assert lvl_resp.snapshot.rendered_count == 1
    assert len(writes) == 1 and writes[0]["last_level_chip"] == "error"

    # set_filter defaults to persist=False until flush_filter.
    flt_resp = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="set_filter", filter_text="voice").to_control_message(
                "req-3"
            )
        )
    )
    assert flt_resp.accepted is True
    assert flt_resp.persisted is False
    assert len(writes) == 1

    flush_resp = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="flush_filter").to_control_message("req-4")
        )
    )
    assert flush_resp.accepted is True
    assert flush_resp.persisted is True
    assert len(writes) == 2 and writes[1] == {
        "last_level_chip": "error",
        "last_filter": "voice",
    }
    # Second flush with no edits is a no-op.
    noop_flush = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="flush_filter").to_control_message("req-5")
        )
    )
    assert noop_flush.persisted is False
    assert len(writes) == 2

    # Pause + live ingest produces content-free logs.changed event.
    pause_resp = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="toggle_pause").to_control_message("req-6")
        )
    )
    assert pause_resp.snapshot is not None and pause_resp.snapshot.paused is True
    evt = handler.ingest_record(
        "CRITICAL", "tldw.app.db", "2026-12-23 09:00:04 - tldw.app.db - CRITICAL - secret-free"
    )
    assert evt is not None
    evt_payload = evt.to_payload()
    assert set(evt_payload) == {
        "revision",
        "total_buffered",
        "error_count",
        "paused",
        "pending_while_paused",
    }
    assert evt.total_buffered == 5
    assert evt.error_count == 2
    assert evt.paused is True
    assert evt.pending_while_paused == 1

    # Copy visible & Copy all.
    copy_vis = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="copy_visible").to_control_message("req-7")
        )
    )
    assert copy_vis.copy is not None and copy_vis.copy.ok is True
    assert "voice failed" in copy_vis.copy.text
    assert "boot ok" not in copy_vis.copy.text

    copy_all = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="copy_all").to_control_message("req-8")
        )
    )
    assert copy_all.copy is not None and copy_all.copy.count == 4

    # Bug report accepted when callback is wired; refused cleanly when unavailable.
    bug_ok = LogsCommandResponse.from_control_message(
        handler.handle_message(
            LogsCommandRequest(action="report_bug").to_control_message("req-9")
        )
    )
    assert bug_ok.accepted is True and bug_ok.reason is None
    assert bug_reports == [True]

    no_bug_handler = LogsProtocolHandler(service)
    bug_refused = LogsCommandResponse.from_control_message(
        no_bug_handler.handle_message(
            LogsCommandRequest(action="report_bug").to_control_message("req-10")
        )
    )
    assert bug_refused.accepted is False
    assert bug_refused.reason == "bug_report_unavailable"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("payload", "expected_code"),
    [
        ({"action": "unknown"}, "invalid_logs_action"),
        ({"action": "set_level"}, "invalid_logs_level_chip"),
        ({"action": "set_level", "level_chip": "debug"}, "invalid_logs_level_chip"),
        (
            {"action": "set_level", "level_chip": "error", "paused": True},
            "unexpected_command_field",
        ),
        (
            {"action": "set_filter", "filter_text": "a\x00b"},
            "invalid_logs_filter_text",
        ),
        (
            {"action": "set_filter", "filter_text": "x" * (MAX_LOGS_FILTER_TEXT_CHARS + 1)},
            "invalid_logs_filter_text",
        ),
        ({"action": "set_paused", "paused": "yes"}, "invalid_payload_field"),
        ({"action": "copy_all", "persist": True}, "unexpected_command_field"),
    ],
)
def test_logs_command_validation_rejects_malformed_inputs(
    payload: dict[str, Any], expected_code: str
) -> None:
    with pytest.raises(ControlProtocolError, match=f"^{expected_code}$"):
        LogsCommandRequest.from_payload(payload)


@pytest.mark.unit
def test_logs_protocol_handler_ingest_record_dedups_seeded_sequences() -> None:
    """Live ingest skips records already covered by ``seeded_through``."""
    records = _sample_records()
    service = LogsViewService(
        read_buffer_snapshot=lambda: (len(records), records),
        read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
        read_setting=lambda _s, _k, default=None: default,
        save_settings=lambda _u: None,
    )
    handler = LogsProtocolHandler(service)
    snap = handler.handle_snapshot(LogsSnapshotRequest(reseed=True))
    assert snap.seeded_through == 4
    rev_after_seed = handler.revision

    # Sequence <= seeded_through is already in the buffer and must be ignored.
    assert (
        handler.ingest_record(
            "ERROR", "tldw.app.tts", records[-1][2], sequence=4
        )
        is None
    )
    assert (
        handler.ingest_record(
            "INFO", "tldw.app.boot", records[1][2], sequence=2
        )
        is None
    )
    assert handler.revision == rev_after_seed
    assert len(service.records) == 4

    # Sequence > seeded_through appends and advances revision.
    evt = handler.ingest_record(
        "ERROR",
        "tldw.app.live",
        "2026-12-23 09:00:05 - tldw.app.live - ERROR - new live row",
        sequence=5,
    )
    assert evt is not None
    assert evt.total_buffered == 5
    assert evt.revision == rev_after_seed + 1


@pytest.mark.unit
def test_logs_copy_view_truncates_oldest_lines_within_byte_budget() -> None:
    """Oversized copy replies trim oldest lines honestly instead of faulting the frame."""
    lines = [
        f"2026-12-23 09:00:0{i} - tldw.test - INFO - café line {i} " + ("x" * 20)
        for i in range(6)
    ]
    raw_text = "\n".join(lines)
    payload = LogsCopyPayload(
        ok=True,
        text=raw_text,
        count=len(lines),
        notice="Copied 6 log lines",
    )
    budget = len(lines[-1].encode("utf-8")) + len(lines[-2].encode("utf-8")) + 4
    view = LogsCopyView.from_copy_payload(payload, max_bytes=budget)
    assert view.ok is True
    assert len(view.text.encode("utf-8")) <= budget
    assert lines[-1] in view.text
    assert lines[-2] in view.text
    assert lines[0] not in view.text
    assert view.count == 2
    assert "trimmed to" in view.notice

    # Even a single line larger than budget stays within max_bytes.
    tiny = LogsCopyView.from_copy_payload(payload, max_bytes=12)
    assert len(tiny.text.encode("utf-8")) <= 12
    assert "trimmed to" in tiny.notice


@pytest.mark.unit
def test_logs_filter_text_bound_counts_unicode_code_points() -> None:
    """MAX_LOGS_FILTER_TEXT_CHARS counts Unicode code points, matching Rust .chars().count()."""
    ok_text = "é" * MAX_LOGS_FILTER_TEXT_CHARS
    assert len(ok_text.encode("utf-8")) == MAX_LOGS_FILTER_TEXT_CHARS * 2
    req = LogsCommandRequest(action="set_filter", filter_text=ok_text)
    assert req.filter_text == ok_text

    with pytest.raises(ControlProtocolError, match="^invalid_logs_filter_text$"):
        LogsCommandRequest(action="set_filter", filter_text="é" * (MAX_LOGS_FILTER_TEXT_CHARS + 1))


@pytest.mark.unit
def test_logs_protocol_models_reject_missing_fields_with_protocol_error() -> None:
    """Missing required payload keys raise ControlProtocolError, never raw KeyError."""
    fixtures = export_logs_protocol_fixtures()

    snap_payload = dict(fixtures["logs_snapshot_response_empty.json"]["payload"])
    snap_payload.pop("header_label")
    with pytest.raises(ControlProtocolError, match="^missing_payload_field$"):
        LogsSnapshotResponse.from_payload(snap_payload)

    cmd_payload = dict(fixtures["logs_command_set_level_response.json"]["payload"])
    cmd_payload.pop("accepted")
    with pytest.raises(ControlProtocolError, match="^missing_payload_field$"):
        LogsCommandResponse.from_payload(cmd_payload)

    evt_payload = dict(fixtures["logs_changed_event.json"]["payload"])
    evt_payload.pop("pending_while_paused")
    with pytest.raises(ControlProtocolError, match="^missing_payload_field$"):
        LogsChangedEvent.from_payload(evt_payload)


@pytest.mark.unit
def test_logs_snapshot_response_rejects_bad_schema_or_inconsistent_counts() -> None:
    base = export_logs_protocol_fixtures()["logs_snapshot_response_empty.json"]["payload"]

    bad_schema = dict(base, schema_version=99)
    with pytest.raises(ControlProtocolError, match="^unsupported_logs_schema_version$"):
        LogsSnapshotResponse.from_payload(bad_schema)

    bad_count = dict(base, rendered_count=3)
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse.from_payload(bad_count)

    bad_error_idx = dict(base, error_row_indices=[0])
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse.from_payload(bad_error_idx)

    # Non-string unhashable header_status must raise ControlProtocolError, not TypeError.
    bad_header_status = dict(base, header_status=["ready"])
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse.from_payload(bad_header_status)

    # Snapshot cross-field invariants.
    populated = export_logs_protocol_fixtures()["logs_snapshot_response_populated.json"]["payload"]
    bad_visible = dict(populated, visible_total=0)
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse.from_payload(bad_visible)

    bad_is_empty = dict(populated, is_empty=True)
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse.from_payload(bad_is_empty)

    bad_error_count = dict(populated, error_count=99)
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse.from_payload(bad_error_count)


@pytest.mark.unit
def test_logs_protocol_handler_async_yields_backfill_and_offloads_persistence() -> None:
    """Async handler yields between backfill chunks and offloads config writes off-loop."""

    async def scenario() -> None:
        records = tuple(
            (
                "ERROR" if idx % 2 else "INFO",
                f"tldw.chunk.{idx}",
                f"2026-12-23 09:00:0{idx} - tldw.chunk.{idx} - INFO - row {idx}",
            )
            for idx in range(6)
        )
        main_tid = threading.get_ident()
        write_tids: list[int] = []

        service = LogsViewService(
            mount_seed_records=2,
            backfill_chunk_records=2,
            read_buffer_snapshot=lambda: (len(records), records),
            read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
            read_setting=lambda _s, _k, default=None: default,
            save_settings=lambda _u: write_tids.append(threading.get_ident()),
        )
        handler = LogsProtocolHandler(service)

        # Verify a sibling coroutine gets scheduled during chunked backfill yields.
        sibling_ticks = 0
        stop_sibling = False

        async def sibling() -> None:
            nonlocal sibling_ticks
            while not stop_sibling:
                sibling_ticks += 1
                await asyncio.sleep(0)

        ticker = asyncio.create_task(sibling())
        try:
            snap_msg = await handler.handle_message_async(
                LogsSnapshotRequest(reseed=True).to_control_message("req-async-1")
            )
            stop_sibling = True
            await ticker
        finally:
            if not ticker.done():
                ticker.cancel()

        snap = LogsSnapshotResponse.from_control_message(snap_msg)
        assert snap.total_buffered == 6
        assert snap.seeded_through == 6
        assert sibling_ticks >= 2

        # Persistence runs via asyncio.to_thread, never blocking the event loop thread.
        cmd_msg = await handler.handle_message_async(
            LogsCommandRequest(action="set_level", level_chip="error").to_control_message(
                "req-async-2"
            )
        )
        cmd = LogsCommandResponse.from_control_message(cmd_msg)
        assert cmd.accepted is True
        assert cmd.persisted is True
        assert len(write_tids) == 1
        assert write_tids[0] != main_tid

    asyncio.run(scenario())


@pytest.mark.loopback_network
def test_logs_protocol_round_trips_over_control_broker_and_coalesces_overflow() -> None:
    """ADR-385 Rule 4: real CanvasControlBroker/Client carries Logs RPCs and coalesces bursts."""

    async def scenario() -> None:
        records = _sample_records()
        service = LogsViewService(
            read_buffer_snapshot=lambda: (len(records), records),
            read_all_lines=lambda: tuple(msg for _l, _n, msg in records),
            read_setting=lambda _s, _k, default=None: default,
            save_settings=lambda _u: None,
        )
        handler = LogsProtocolHandler(service)

        # Tiny event queue (maxsize=2) to prove logs.changed bursts coalesce instead of faulting.
        broker = CanvasControlBroker(
            runtime_snapshot_id="a" * 64,
            max_queued_events=2,
        )
        await broker.start()
        launch = broker.issue_child("logs-host-1")

        client = CanvasControlClient(
            launch.environment,
            runtime_snapshot_id="a" * 64,
            handler=handler.handle_message_async,
        )
        try:
            await client.start()

            # 1. Request snapshot over real framed loopback channel.
            snap_reply = await broker.request(
                "logs-host-1",
                "logs.snapshot.request",
                {"reseed": True},
                timeout=5.0,
            )
            snap = LogsSnapshotResponse.from_control_message(snap_reply)
            assert snap.total_buffered == 4
            assert snap.revision == 1

            # 2. Issue a host-validated command over the same channel.
            cmd_reply = await broker.request(
                "logs-host-1",
                "logs.command.request",
                {"action": "set_level", "level_chip": "error"},
                timeout=5.0,
            )
            cmd = LogsCommandResponse.from_control_message(cmd_reply)
            assert cmd.accepted is True
            assert cmd.snapshot is not None
            assert cmd.snapshot.rendered_count == 1

            # 2b. Host-side validation rejects invalid action cleanly over the wire.
            with pytest.raises(ControlProtocolError, match="^invalid_logs_action$"):
                await broker.request(
                    "logs-host-1",
                    "logs.command.request",
                    {"action": "bogus"},
                    timeout=5.0,
                )

            # 3. Burst 8 logs.changed events past max_queued_events=2: channel stays alive
            #    and coalesces strictly to 1 queued event holding the latest revision.
            for idx in range(8):
                evt = handler.ingest_record(
                    "ERROR",
                    "tldw.burst",
                    f"2026-12-23 09:05:0{idx} - tldw.burst - ERROR - burst {idx}",
                )
                assert evt is not None
                await client.send_logs_changed_event(evt.to_payload())

            # Reconcile via snapshot request (also acts as a barrier proving the
            # connection did NOT close with event_backpressure).
            reconciled_reply = await broker.request(
                "logs-host-1",
                "logs.snapshot.request",
                {},
                timeout=5.0,
            )
            reconciled = LogsSnapshotResponse.from_control_message(reconciled_reply)
            assert reconciled.total_buffered == 12
            assert reconciled.revision == handler.revision

            queued_evt = await broker.next_event("logs-host-1", timeout=2.0)
            decoded_evt = LogsChangedEvent.from_control_message(queued_evt)
            assert decoded_evt.revision == handler.revision
            assert decoded_evt.total_buffered == 12
            with pytest.raises(TimeoutError):
                await broker.next_event("logs-host-1", timeout=0.05)

            # 4. Fill the bounded canvas.events queue completely (2/2), then push logs.changed:
            #    logs.changed sits in the coalesced side slot and is never dropped by canvas traffic.
            await client.send_event(
                {
                    "event_id": "c1",
                    "kind": "canvas.updated",
                    "canvas_id": "canvas-1",
                    "revision_id": "rev-1",
                    "metadata": {},
                }
            )
            await client.send_event(
                {
                    "event_id": "c2",
                    "kind": "canvas.updated",
                    "canvas_id": "canvas-1",
                    "revision_id": "rev-2",
                    "metadata": {},
                }
            )
            after_full_evt = handler.ingest_record(
                "ERROR",
                "tldw.burst",
                "2026-12-23 09:06:00 - tldw.burst - ERROR - after canvas full",
            )
            assert after_full_evt is not None
            await client.send_logs_changed_event(after_full_evt.to_payload())

            # Barrier ensures the broker has processed all 3 frames before draining.
            await broker.request(
                "logs-host-1",
                "logs.snapshot.request",
                {},
                timeout=5.0,
            )
            drained = [
                await broker.next_event("logs-host-1", timeout=2.0),
                await broker.next_event("logs-host-1", timeout=2.0),
                await broker.next_event("logs-host-1", timeout=2.0),
            ]
            # Causal FIFO: canvas.events queued before logs.changed drain first.
            assert [m.message_type for m in drained[:2]] == [
                "canvas.events",
                "canvas.events",
            ]
            assert [m.payload["event_id"] for m in drained[:2]] == ["c1", "c2"]
            assert drained[2].message_type == "logs.changed"
            assert LogsChangedEvent.from_control_message(drained[2]).total_buffered == 13
        finally:
            await client.aclose()
            await broker.aclose()

    asyncio.run(scenario())


@pytest.mark.loopback_network
def test_continuous_logs_changed_never_starves_relay_or_console_events() -> None:
    """FIFO-anchored coalescing prevents active logging from starving relay/console events."""

    async def scenario() -> None:
        service = LogsViewService(
            read_setting=lambda _s, _k, default=None: default,
            save_settings=lambda _u: None,
        )
        handler = LogsProtocolHandler(service)
        broker = CanvasControlBroker(runtime_snapshot_id="b" * 64)
        await broker.start()
        launch = broker.issue_child("logs-host-fifo")
        client = CanvasControlClient(
            launch.environment,
            runtime_snapshot_id="b" * 64,
            handler=handler.handle_message_async,
        )
        try:
            await client.start()
            await client.send_relay_event(
                "relay.approval.cleared",
                {"round_id": "round-logs-non-starve", "resolution": "approved"},
            )
            await client.send_relay_event("console.changed", {"sequence": 1})
            for idx in range(5):
                spam_evt = handler.ingest_record(
                    "INFO",
                    "tldw.spam",
                    f"2026-12-23 09:07:0{idx} - tldw.spam - INFO - burst {idx}",
                )
                assert spam_evt is not None
                await client.send_logs_changed_event(spam_evt.to_payload())
            await broker.request(
                "logs-host-fifo", "logs.snapshot.request", {}, timeout=5.0
            )
            first = await broker.next_event("logs-host-fifo", timeout=2.0)
            # Even if more logs arrive before the next poll, console.changed still drains next.
            more_evt = handler.ingest_record(
                "INFO", "tldw.spam", "2026-12-23 09:07:09 - tldw.spam - INFO - more"
            )
            assert more_evt is not None
            await client.send_logs_changed_event(more_evt.to_payload())
            await broker.request(
                "logs-host-fifo", "logs.snapshot.request", {}, timeout=5.0
            )
            second = await broker.next_event("logs-host-fifo", timeout=2.0)
            third = await broker.next_event("logs-host-fifo", timeout=2.0)
            assert first.message_type == "relay.approval.cleared"
            assert second.message_type == "console.changed"
            assert third.message_type == "logs.changed"
            assert LogsChangedEvent.from_control_message(third).total_buffered == 6
        finally:
            await client.aclose()
            await broker.aclose()

    asyncio.run(scenario())


@pytest.mark.unit
def test_pause_freezes_rendered_lines_until_resumed() -> None:
    """Pause freezes rendered lines while live buffer/pending counts keep advancing."""
    service = LogsViewService(max_records=100, max_rendered_lines=2)
    service.set_level_chip("all")
    for idx in range(4):
        service.append_record("INFO", "app", f"line {idx}")
    handler = LogsProtocolHandler(service)

    paused_resp = handler.handle_command(
        LogsCommandRequest(action="set_paused", paused=True)
    )
    assert paused_resp.snapshot is not None
    assert [row.message for row in paused_resp.snapshot.rendered] == ["line 2", "line 3"]

    handler.ingest_record("ERROR", "app", "paused line")
    frozen_snap = handler.handle_snapshot(LogsSnapshotRequest(reseed=False))
    assert frozen_snap.paused is True
    assert frozen_snap.pending_while_paused == 1
    assert frozen_snap.total_buffered == 5
    assert frozen_snap.error_count == 1
    assert [row.message for row in frozen_snap.rendered] == ["line 2", "line 3"]
    assert "paused line" not in [row.message for row in frozen_snap.rendered]
    assert "— paused, 1 new" in frozen_snap.status_line

    # Copy visible while paused copies only from the frozen horizon.
    copy_resp = handler.handle_command(LogsCommandRequest(action="copy_visible"))
    assert copy_resp.copy is not None
    assert "paused line" not in copy_resp.copy.text

    resumed_resp = handler.handle_command(
        LogsCommandRequest(action="set_paused", paused=False)
    )
    assert resumed_resp.snapshot is not None
    assert resumed_resp.snapshot.paused is False
    assert resumed_resp.snapshot.pending_while_paused == 0
    assert [row.message for row in resumed_resp.snapshot.rendered] == [
        "line 3",
        "paused line",
    ]


@pytest.mark.unit
def test_concurrent_async_reseed_and_revert_level_serialize_cleanly() -> None:
    """Overlapping async reseed and revert-in-flight level writes must not race."""
    import time

    raw = tuple(("INFO", "app", f"rec {i}") for i in range(12))
    saved_history: list[dict[str, str]] = []

    def slow_save(updates: dict) -> None:
        snap = dict(updates["logs"])
        if snap.get("last_level_chip") == "error":
            time.sleep(0.05)
        saved_history.append(snap)

    service = LogsViewService(
        read_buffer_snapshot=lambda: (len(raw), raw),
        read_all_lines=lambda: tuple(m for _, _, m in raw),
        read_setting=lambda _s, k, d=None: {"last_level_chip": "info", "last_filter": ""}.get(k, d),
        save_settings=slow_save,
        mount_seed_records=3,
        backfill_chunk_records=2,
    )
    handler = LogsProtocolHandler(service)

    async def scenario() -> None:
        # Overlapping reseed=True calls must never duplicate backfilled records.
        snap1, snap2 = await asyncio.gather(
            handler.handle_snapshot_async(LogsSnapshotRequest(reseed=True)),
            handler.handle_snapshot_async(LogsSnapshotRequest(reseed=True)),
        )
        assert snap1.total_buffered == 12
        assert snap2.total_buffered == 12
        assert len(service.records) == 12

        # Concurrent set_level("error") followed by revert set_level("info")
        # must serialize so disk ends on "info" (TASK-21235).
        r1, r2 = await asyncio.gather(
            handler.handle_command_async(
                LogsCommandRequest(action="set_level", level_chip="error", persist=True)
            ),
            handler.handle_command_async(
                LogsCommandRequest(action="set_level", level_chip="info", persist=True)
            ),
        )
        assert r1.persisted is True
        assert r2.persisted is True
        assert saved_history[-1]["last_level_chip"] == "info"
        assert service.persisted_filter_state == {
            "last_filter": "",
            "last_level_chip": "info",
        }

    asyncio.run(scenario())


@pytest.mark.unit
def test_oversized_saved_filter_and_rendered_lines_and_multiline_copy_stay_valid() -> None:
    """Saved >1024-char filters sanitize cleanly, snapshots stay within frame cap, multiline copy counts stay honest."""
    bad_filter = "x" * (MAX_LOGS_FILTER_TEXT_CHARS + 50) + "\x00tail"
    raw = (("ERROR", "app.dump", "E" * 20_000),)
    service = LogsViewService(
        read_buffer_snapshot=lambda: (1, raw),
        read_all_lines=lambda: (
            "entry 1 line a\nentry 1 line b\nentry 1 line c",
            "entry 2 line a\nentry 2 line b",
        ),
        read_setting=lambda _s, k, d=None: {"last_level_chip": "all", "last_filter": bad_filter}.get(k, d),
        save_settings=lambda _u: None,
    )
    with pytest.raises(ValueError):
        LogsProtocolHandler(service, max_copy_bytes=0)

    handler = LogsProtocolHandler(service, max_copy_bytes=40)
    snap = handler.handle_snapshot(LogsSnapshotRequest(reseed=True))
    assert len(snap.filter_text) == MAX_LOGS_FILTER_TEXT_CHARS
    assert "\x00" not in snap.filter_text

    # Oversized single log line is clamped safely within frame ceiling.
    handler.handle_command(LogsCommandRequest(action="set_filter", filter_text=""))
    snap_all = handler.handle_snapshot(LogsSnapshotRequest(reseed=False))
    assert len(snap_all.rendered) == 1
    assert len(snap_all.rendered[0].message.encode("utf-8")) <= 8 * 1024
    encode_control_frame(snap_all.to_control_message("big-1"))

    # Multiline copy_all counts entries accurately (never kept > total).
    copy_resp = handler.handle_command(LogsCommandRequest(action="copy_all"))
    assert copy_resp.copy is not None
    assert copy_resp.copy.count == 1
    assert "1 of 2 log entries" in copy_resp.copy.notice

    # Explicit null optional fields and impossible snapshot counts are rejected.
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsCommandRequest.from_payload({"action": "toggle_pause", "paused": None})
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsCommandResponse.from_payload(
            {"action": "toggle_pause", "accepted": True, "revision": 1, "reason": None}
        )
    with pytest.raises(ControlProtocolError, match="^invalid_payload_field$"):
        LogsSnapshotResponse(
            schema_version=LOGS_PROTOCOL_SCHEMA_VERSION,
            revision=1,
            seeded_through=1,
            is_empty=False,
            rendered=(),
            rendered_count=0,
            visible_total=5,
            total_buffered=2,
            max_records=100,
            level_chip="all",
            filter_text="",
            chip_counts={"all": 2, "info": 2, "warning": 0, "error": 0},
            paused=False,
            pending_while_paused=0,
            status_line="Showing 0 of 2 lines",
            error_count=0,
            header_status="ready",
            header_label="Listening",
            error_row_indices=(),
        )
