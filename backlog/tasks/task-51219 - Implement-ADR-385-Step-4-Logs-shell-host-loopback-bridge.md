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
Implements the standalone ADR-385 Rule 5 Step 4 host bridge and live parent shell runner for the Logs vertical slice: wires `LogsProtocolHandler` and `LogsViewService` onto `CanvasControlClient` inside an opt-in Python host bridge (`tldw_chatbook/Logs/shell_host_bridge.py`), adds live `--live-logs` parent mode + `health.request`/`shutdown.request` RPCs to `shell-rs`, and verifies the real cross-language Rust parent <-> Python host child loopback over `Canvas/control_protocol.py` v3. Flipping `TAB_LOGS` inside `TldwCli` itself remains gated on ADR-385 Rule 6.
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
- Addressed all Carbon Round-1 review findings (C1–C4, I5–I10, M11–M13) and mypy ratchet fix:
  - C1: Switched Rust launch secret generation to OS CSPRNG (`getrandom` 0.3) and scoped `Command` drop.
  - C2: Scrubbed all 5 `CHATBOOK_CANVAS_CONTROL_*` env keys in `from_environment()` and eliminated double `CanvasControlClient` construction.
  - C3: Hardened `suspend_textual_host_for_shell` (`driver.can_suspend` pre-check, preserved `sys.stdout`/`sys.stderr`, `BaseException` catch inside `ExitStack` so Textual's non-`try/finally` `App.suspend()` always resumes before `set_presentation_hidden(False)`).
  - C4: Locked `LogsBufferHandler` listeners under `_log_records_lock` (typed for mypy) and marshaled off-loop `publish_record` onto the event loop with monotonic revision gating.
  - I5–I10 & M11–M13: Deferred `_shutdown_requested.set()` until `shutdown.response` drains; initialized terminal before host attach (`try_accept_once` + `ChildGuard` + 120s shutdown grace); drove `logs.changed` reconciliation through `state.note_changed_event` with error backoff + dirty-flag rendering; ignored late replies to timed-out/cancelled requests; added strict `HealthResponsePayload`/`ShutdownResponsePayload` + `i64::try_from` deadlines; added `--locked` CI/pytest parity and `ratatui-shell.yml` path trigger.
- Verified: `cargo fmt --all -- --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`, `ruff`, `39/39` targeted pytest (including real Rust <-> Python loopback), and `./scripts/preflight.sh` (exit 0).
<!-- SECTION:NOTES:END -->
