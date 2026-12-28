---
id: TASK-51219
title: Implement ADR-385 Step 4 Logs shell-host loopback bridge
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-28 15:02'
updated_date: '2026-12-28 15:02'
labels:
  - architecture
  - ratatui
  - logs
  - protocol
dependencies:
  - TASK-48352
  - TASK-51218
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Logging_Config.py
  - tldw_chatbook/Logs/shell_host_bridge.py
  - shell-rs/src/transport.rs
  - shell-rs/src/main.rs
  - shell-rs/tests/python_rust_loopback.rs
  - Tests/Logs/test_logs_shell_host_bridge.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements ADR-385 Rule 5 Step 4 for the Logs vertical slice: wires `LogsProtocolHandler` and `LogsViewService` onto `CanvasControlClient` inside a clean opt-in Python host bridge (`tldw_chatbook/Logs/shell_host_bridge.py`), adds live `--live-logs` parent mode + `health.request`/`shutdown.request` RPCs to `shell-rs`, and verifies the real cross-language Rust parent <-> Python host child loopback over `Canvas/control_protocol.py` v3.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `LogsShellHostBridge` wires `LogsProtocolHandler`, `health.request`, `shutdown.request`, and coalesced `logs.changed` push events onto `CanvasControlClient` (v3), and returns `None` from `from_environment` outside shell mode (opt-in only per ADR-385 Rule 6)
- [x] #2 `LogsBufferHandler` exposes optional record listener registration so live redacted log records feed `LogsShellHostBridge` without coupling to Textual
- [x] #3 `suspend_textual_host_for_shell` enforces ADR-385 Rule 3's exact visibility/hold ordering (`set_presentation_hidden(True)` before `batch_update()` + `suspend()`, releasing both before `set_presentation_hidden(False)`)
- [x] #4 `shell-rs` adds `send_health_check`, `send_shutdown`, and opt-in `--live-logs -- <host-cmd>` live parent mode while keeping `--demo` intact
- [x] #5 Cross-language Python <-> Rust loopback tests (`shell-rs/tests/python_rust_loopback.rs` and `Tests/Logs/test_logs_shell_host_bridge.py`) authenticate a real Python host child under Rust's `ShellControlBroker`, exchange snapshots/commands/live `logs.changed` push events, render through `TestBackend`, and verify clean exit code `0` on shutdown
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: N/A (direct implementation of accepted ADR-385 Rule 5 Step 4 for Logs)
Reason: Wires the already-accepted Logs host service, protocol v3 channel, and ratatui Logs view together end-to-end with opt-in activation.
```

1. Add lightweight `add_record_listener` / `remove_record_listener` hook on `LogsBufferHandler` in `tldw_chatbook/Logging_Config.py`.
2. Add `tldw_chatbook/Logs/shell_host_bridge.py` (`LogsShellHostBridge`, `suspend_textual_host_for_shell`, and standalone opt-in CLI `python -m tldw_chatbook.Logs.shell_host_bridge`).
3. Add `send_health_check`, `send_shutdown` to `shell-rs/src/transport.rs` and `--live-logs` live host mode to `shell-rs/src/main.rs`.
4. Add `shell-rs/tests/python_rust_loopback.rs` and `Tests/Logs/test_logs_shell_host_bridge.py` proving live Rust parent <-> Python host loopback.
5. Verify Rust (`cargo fmt`, `cargo clippy`, `cargo test`), Python (`ruff`, pytest), and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Implemented opt-in `LogsShellHostBridge`, `suspend_textual_host_for_shell`, and `python -m tldw_chatbook.Logs.shell_host_bridge` in `tldw_chatbook/Logs/shell_host_bridge.py` plus listener hooks on `LogsBufferHandler` (`tldw_chatbook/Logging_Config.py`).
- Extended `shell-rs` (`src/transport.rs`, `src/main.rs`) with `send_health_check`, `send_shutdown`, and `--live-logs -- <host-cmd>` live parent mode.
- Added cross-language Rust parent <-> Python host loopback tests in `shell-rs/tests/python_rust_loopback.rs` and `Tests/Logs/test_logs_shell_host_bridge.py`.
<!-- SECTION:NOTES:END -->
