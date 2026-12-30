---
id: TASK-48350
title: Define Logs protocol surface and shared JSON fixtures
status: Done
assignee: []
created_date: '2026-12-23 12:15'
updated_date: '2026-12-23 12:15'
labels:
  - architecture
  - ratatui
  - logs
  - protocol
dependencies:
  - TASK-48349
priority: medium
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Canvas/control_protocol.py
  - tldw_chatbook/Logs/protocol.py
  - tldw_chatbook/Utils/logs_service.py
  - Tests/fixtures/protocol/logs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-385 Rule 5 Step 2 requires each migrating destination (starting with Logs after Step 1 `TASK-48349`) to expose a typed protocol surface riding the existing `Canvas/control_protocol.py` framing and envelope (Rule 4: no second framing), with host-side command validation, coalescable content-free change events (overflow is not a fault), and deterministic JSON fixture files shared by both Python tests and the future Rust ratatui client tests so the two sides cannot drift unnoticed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `tldw_chatbook/Canvas/control_protocol.py` supports Logs request/response/event frames (`logs.snapshot.request`/`response`, `logs.command.request`/`response`, `logs.changed`) with strict field/type validation and coalescing overflow handling for `logs.changed` without altering existing Canvas or ADR-236 relay behavior
- [x] #2 `tldw_chatbook/Logs/protocol.py` defines typed read models, host-validated commands, content-free `logs.changed` events, and an app-free/Textual-free `LogsProtocolHandler` driving `LogsViewService`
- [x] #3 Canonical JSON fixture files are exported under `Tests/fixtures/protocol/logs/` by driving real `LogsViewService` + `LogsProtocolHandler` through `encode_control_frame`/`decode_control_frame`, with a Python test pinning byte-for-byte reproducibility and round-trip decoding
- [x] #4 Tests verify protocol validation (positive + invalid command rejections), loopback transport round-trip + coalescing overflow over `CanvasControlBroker`/`CanvasControlClient`, and a subprocess import guard proving `tldw_chatbook.Logs.protocol` loads without Textual
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rules 4 and 5 Step 2)
Reason: Adds typed Logs frames to the existing `Canvas/control_protocol.py` envelope, implements the app-free `Logs/protocol.py` handler, and exports deterministic JSON fixtures for Step 3's Rust ratatui client.
```

1. Extend `tldw_chatbook/Canvas/control_protocol.py` with `logs.snapshot.request`/`response`, `logs.command.request`/`response`, `logs.changed`, coalescable event enqueueing for `logs.changed` (`_COALESCABLE_EVENT_TYPES`), and `CanvasControlClient.send_logs_changed_event`.
2. Create `tldw_chatbook/Logs/protocol.py` implementing typed dataclasses (`LogsRenderedLine`, `LogsCopyView`, `LogsSnapshotRequest`, `LogsSnapshotResponse`, `LogsCommandRequest`, `LogsCommandResponse`, `LogsChangedEvent`), strict host-side command validation, `LogsProtocolHandler`, and deterministic `export_logs_protocol_fixtures()` / `write_logs_protocol_fixtures()`.
3. Export canonical JSON fixtures to `Tests/fixtures/protocol/logs/`.
4. Add unit, fixture-reproducibility, negative-control, and loopback `CanvasControlBroker`/`CanvasControlClient` transport tests in `Tests/Logs/test_logs_protocol.py` plus a Textual-free import guard in `Tests/Architecture/test_layer_direction.py`.
5. Run targeted tests (`Tests/Logs/test_logs_protocol.py`, `Tests/Canvas/test_control_protocol.py`, `Tests/Architecture/test_layer_direction.py`, `Tests/Performance/test_ui_ready_module_census.py`), `ruff`, and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Extended `tldw_chatbook/Canvas/control_protocol.py` (ADR-385 Rule 4: single framing, no second protocol) with `logs.snapshot.request`/`response`, `logs.command.request`/`response`, `logs.changed`, strict field/type validation, `_COALESCABLE_EVENT_TYPES` + `_enqueue_coalescable_event` (coalescing overflow for `logs.changed` without closing the channel, leaving Canvas/relay `event_backpressure` and `_RELAY_EVENT_TYPES` untouched), and `CanvasControlClient.send_logs_changed_event`.
- Created `tldw_chatbook/Logs/protocol.py` (app-free, Textual-free, Layer 2 domain) with `LOGS_PROTOCOL_SCHEMA_VERSION = 1`, `MAX_LOGS_FILTER_TEXT_CHARS = 1024`, typed frozen models (`LogsRenderedLine`, `LogsCopyView`, `LogsSnapshotRequest`, `LogsSnapshotResponse`, `LogsCommandRequest`, `LogsCommandResponse`, `LogsChangedEvent`), strict host-side command validation, `LogsProtocolHandler` driving `LogsViewService`, and deterministic `export_logs_protocol_fixtures()` / `write_logs_protocol_fixtures()`.
- Exported 28 canonical JSON fixtures + `README.md` under `Tests/fixtures/protocol/logs/` (26 valid framed `ControlMessage` envelopes covering empty/populated/capped+paused snapshots, every command request/response including `set_paused`, `set_filter` with `persist=true`, empty `copy_visible`, accepted & refused `report_bug`, `logs.changed`, plus `logs_control_error_response.json` and `logs_invalid_commands.json` negative controls for shared Python/Rust validation).
- Addressed Fable code review round 1 findings:
  - Emitted deterministic positive `deadline_ms` (`FIXTURE_REQUEST_DEADLINE_MS`) on all request fixtures so golden request fixtures are valid to send to `CanvasControlClient`.
  - Added `LogsProtocolHandler.handle_message_async` / `handle_snapshot_async` (chunked backfill yielding `await asyncio.sleep(0)` per TASK-34966) and `handle_command_async` (offloading `write_filter_state` via `asyncio.to_thread` per TASK-21124).
  - Added optional `sequence: int | None` dedup to `LogsProtocolHandler.ingest_record` against `service.seeded_through`.
  - Bounded `LogsCopyView.from_copy_payload` to `MAX_LOGS_COPY_BYTES` with oldest-lines-first truncation and honest disclosure so worst-case 10k-line `copy_all` never faults with `payload_value_too_large`.
  - Replaced drop-newest `_enqueue_coalescable_event` in `Canvas/control_protocol.py` with a per-type `coalesced_events` side slot + `event_ready` event drained before `state.events`, so `logs.changed` is never dropped even when `canvas.events` fills the bounded queue.
  - Hardened `from_payload` key validation (`missing_payload_field` instead of `KeyError`), non-string `header_status` handling, snapshot cross-field invariants (`visible_total >= rendered_count`, `is_empty`, `error_count`), and added `python -m tldw_chatbook.Logs.protocol` CLI regeneration.
- Added `Tests/Logs/test_logs_protocol.py` (17 tests covering fixture reproducibility, dedup, byte-budget truncation, Unicode code-point filter bound, missing-field/invariant rejections, async backfill/offload, and loopback `CanvasControlBroker`/`CanvasControlClient` transport + coalescing under full canvas queue) and `Tests/Architecture/test_layer_direction.py::test_logs_protocol_imports_without_textual`.
- Verification:
  - `pytest -q Tests/Logs/test_logs_protocol.py Tests/Canvas/test_control_protocol.py Tests/Architecture/test_layer_direction.py Tests/Performance/test_ui_ready_module_census.py`: 90/90 passed (boot residency `1037/1042`, headroom 5).
  - `ruff check --select F,E9`: clean.
  - `./scripts/preflight.sh` (with pinned mypy ratchet): exit 0.
<!-- SECTION:NOTES:END -->
