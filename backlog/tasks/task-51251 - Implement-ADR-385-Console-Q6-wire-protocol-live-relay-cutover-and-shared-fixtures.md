---
id: TASK-51251
title: Implement ADR-385 Console Q6 wire protocol, live relay cutover, and shared fixtures
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-28 23:12'
updated_date: '2026-12-28 23:12'
labels:
  - architecture
  - ratatui
  - console
  - protocol
dependencies:
  - TASK-51250
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Canvas/control_protocol.py
  - tldw_chatbook/Web_Server/served_console_app.py
  - tldw_chatbook/Web_Server/served_relay_publisher.py
  - tldw_chatbook/Logs/shell_host_bridge.py
  - tldw_chatbook/Chat/console_protocol_fixtures.py
  - Tests/fixtures/protocol/console/
  - Tests/Chat/test_console_q6_protocol.py
  - shell-rs/src/console_protocol.rs
  - shell-rs/src/protocol.rs
  - shell-rs/tests/console_protocol_fixtures.rs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Completes Step 2 of the ADR-385 Console vertical slice (Rules 4, 5, and 8): wires the Q6 `console.reply_tail.request`/`console.reply_tail.response` RPC onto `Canvas/control_protocol.py`, `Web_Server/served_console_app.py`, and `Logs/shell_host_bridge.py`; cuts `Web_Server/served_relay_publisher.py` over to event-on-append `console.changed` invalidations (replacing the 0.5 s timer wait for streaming reply text while coalescing bursts in both the relay queue and `CanvasControlBroker`); exports deterministic LF-only golden JSON fixtures under `Tests/fixtures/protocol/console/`; and implements strict Rust Console protocol models and cross-language fixture parity tests in `shell-rs/`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `Canvas/control_protocol.py`, `Web_Server/served_console_app.py`, and `Logs/shell_host_bridge.py` support `console.reply_tail.request` -> `console.reply_tail.response` and coalesce `console.changed` bursts without overflowing or starving `relay.approval.*` / `canvas.events`
- [x] #2 `ServedRelayPublisher` attaches `ConsoleRemoteProjection.attach_reply_append_stream()` and publishes `console.changed` immediately on reply-text append without waiting for the 0.5 s poll interval, detaching cleanly on `aclose()`
- [x] #3 Deterministic LF-only shared JSON fixtures live in `Tests/fixtures/protocol/console/` and are validated by both Python (`Tests/Chat/test_console_q6_protocol.py`) and Rust (`shell-rs/tests/console_protocol_fixtures.rs`)
- [x] #4 `shell-rs/src/console_protocol.rs` passes `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, and `cargo test --locked`, and Python targeted tests + `ruff` pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of ADR-385 Rules 4, 5 (Step 2), and 8 (Q6 wire protocol, relay cutover, and shared Python/Rust JSON fixtures).
```

1. Register `console.reply_tail.request`/`response` and coalesced `console.changed` handling in `tldw_chatbook/Canvas/control_protocol.py`.
2. Add `console.reply_tail.request` handling in `tldw_chatbook/Web_Server/served_console_app.py`, live event-on-append relay cutover in `tldw_chatbook/Web_Server/served_relay_publisher.py`, and optional `console_handler` + `publish_console_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`.
3. Add deterministic fixture generator `tldw_chatbook/Chat/console_protocol_fixtures.py` and export `Tests/fixtures/protocol/console/*.json`.
4. Add Rust Console protocol types (`shell-rs/src/console_protocol.rs`), register Console message types in `shell-rs/src/protocol.rs`, and add cross-language fixture parity tests (`shell-rs/tests/console_protocol_fixtures.rs`).
5. Verify Python + Rust + ruff + Carbon review and open stacked PR on top of PR #4594.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added `console.reply_tail.request`/`console.reply_tail.response` and `ConsoleEventBuffer.publish_coalesced` for `console.changed` bursts in `tldw_chatbook/Canvas/control_protocol.py`.
- Added `console.reply_tail.request` dispatch in `tldw_chatbook/Web_Server/served_console_app.py`, live event-on-append Q6 relay cutover in `tldw_chatbook/Web_Server/served_relay_publisher.py`, and `console_handler` + `publish_console_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`.
- Added deterministic golden fixture generator (`tldw_chatbook/Chat/console_protocol_fixtures.py`) and exported `Tests/fixtures/protocol/console/*.json` (LF-only, cross-checked by Python & Rust).
- Added typed Rust Console protocol models (`shell-rs/src/console_protocol.rs`) and fixture parity tests (`shell-rs/tests/console_protocol_fixtures.rs`): exact `ConsoleCommandReceipt.public()` + `payload_fingerprint` schema, live + saved discovery/history `ConsoleSnapshot` row shapes, 64 KiB `console_payload_too_large` budget parity, Unicode scalar offset invariants (`offset + delta.chars().count() <= total_chars`), `validate_opaque_identifier`, strict null-field rejection, and `to_control_message` builders (`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` 21/21 green).
- Hardened Python Q6 relay & bridge after Carbon Round-1 review: `ServedRelayPublisher` gates `poll_changes()` on `poll_interval` (never per Q6 token wake), coalesces `poll_changes()` into `projection.events`, forwards `reset_required=True` from `projection.events.read(...)`, and cleans up stream attachment in `finally`; `LogsShellHostBridge` guards closed loops and returns `"authority_unavailable"` when `console_handler` is unwired; `ConsoleRemoteProjection.read_reply_tail()` validates 64-char lowercase hex SHA-256 digests.
- Verified Python tests (`test_console_q6_protocol.py` 8/8, `test_console_remote_q6_reply_tail.py`, `test_served_relay_publisher.py`, `Tests/Logs/`, `test_mobile_service.py`, `test_module_size_ratchet.py`: 320/320), `ruff`, and `./scripts/preflight.sh` exit 0.
<!-- SECTION:NOTES:END -->
