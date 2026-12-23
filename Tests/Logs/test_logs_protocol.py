"""Protocol surface, fixture reproducibility, and transport tests for Logs (ADR-385 Rule 5 Step 2)."""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from tldw_chatbook.Canvas.control_protocol import (
    CONTROL_PROTOCOL_VERSION,
    CanvasControlBroker,
    CanvasControlClient,
    ControlMessage,
    ControlProtocolError,
    decode_control_frame,
    encode_control_frame,
)
from tldw_chatbook.Logs.protocol import (
    LOGS_PROTOCOL_SCHEMA_VERSION,
    MAX_LOGS_FILTER_TEXT_CHARS,
    LogsChangedEvent,
    LogsCommandRequest,
    LogsCommandResponse,
    LogsProtocolHandler,
    LogsSnapshotRequest,
    LogsSnapshotResponse,
    export_logs_protocol_fixtures,
)
from tldw_chatbook.Utils.logs_service import LogsViewService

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

    committed_names = sorted(path.name for path in FIXTURES_DIR.glob("*.json"))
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
            f"Fixture {filename} is out of date; regenerate via write_logs_protocol_fixtures"
        )
        loaded = json.loads(raw_text)
        if filename == "logs_invalid_commands.json":
            assert loaded["schema_version"] == LOGS_PROTOCOL_SCHEMA_VERSION
            assert len(loaded["cases"]) >= 5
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

        async def dispatch(message: ControlMessage) -> ControlMessage:
            return handler.handle_message(message)

        client = CanvasControlClient(
            launch.environment,
            runtime_snapshot_id="a" * 64,
            handler=dispatch,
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
            #    and coalesces to the latest revision.
            for idx in range(8):
                evt = handler.ingest_record(
                    "ERROR",
                    "tldw.burst",
                    f"2026-12-23 09:05:0{idx} - tldw.burst - ERROR - burst {idx}",
                )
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
        finally:
            await client.aclose()
            await broker.aclose()

    asyncio.run(scenario())
