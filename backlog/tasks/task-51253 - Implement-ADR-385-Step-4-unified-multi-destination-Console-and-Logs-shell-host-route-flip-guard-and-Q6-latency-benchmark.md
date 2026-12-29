---
id: TASK-51253
title: Implement ADR-385 Step 4 unified multi-destination Console and Logs shell, host route-flip guard, and Q6 latency benchmark
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-29 13:45'
updated_date: '2026-12-29 13:45'
labels:
  - architecture
  - ratatui
  - console
  - logs
  - shell-rs
dependencies:
  - TASK-51252
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - shell-rs/src/shell_router.rs
  - shell-rs/src/logs_view.rs
  - shell-rs/src/main.rs
  - shell-rs/tests/shell_router.rs
  - shell-rs/tests/python_rust_shell_router_loopback.rs
  - tldw_chatbook/Chat/console_shell_host.py
  - Tests/Chat/test_console_shell_host_loopback.py
  - scripts/benchmark_console_q6_latency.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements Step 4 of the ADR-385 Console + Logs vertical slice: introduces a unified multi-destination Ratatui shell router (`shell-rs/src/shell_router.rs`) that owns both `Console` (`"console"`) and `Logs` (`"logs"`) over one authenticated `ShellControlSession`, switches live destinations via generated `ShellContract` shortcuts (`Ctrl+2`/`F3`, compatibility aliases) while keeping background `console.changed` and `logs.changed` pushes coalesced and surfacing global attention badges across views, wires `--live-shell -- <host-cmd>` into `shell-rs/src/main.rs`, adds the ADR-385 Rule 5 route-flip ownership helper + real app-attached `AppConsoleShellBridge` in `tldw_chatbook/Chat/console_shell_host.py` (ensuring flipped routes have one owner and pause Textual's hidden poll loop), and adds a reproducible ADR-385 Rule 9 Q6 reply-append latency benchmark (`scripts/benchmark_console_q6_latency.py`) measuring event-on-append vs unbiased phase-stratified timer-poll latency over the real loopback channel.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `shell-rs/src/shell_router.rs` + `shell-rs/src/logs_view.rs` switch between `"console"` (Console, `Ctrl+2`) and `"logs"` (Logs, `F3`) via generated `ShellContract` global destination shortcuts while preserving each destination's state, draining both `console.changed` and `logs.changed` without cross-interference, and propagating global attention badges across views
- [x] #2 `tldw-shell --live-shell -- <host-cmd>` drives both Console and Logs over one authenticated `ShellControlSession` (with `--live-logs` and `--live-console` retained for compatibility) and handles unmigrated destinations cleanly without tearing down the session
- [x] #3 `tldw_chatbook/Chat/console_shell_host.py` provides `ConsoleShellRouteGuard` (ADR-385 Rule 5 one-owner route-flip policy) and `AppConsoleShellBridge` helper wiring real `app.console_runtime` + `LogsBufferHandler` + `ServedRelayPublisher` onto `LogsShellHostBridge`
- [x] #4 `scripts/benchmark_console_q6_latency.py` measures Q6 event-on-append vs unbiased phase-stratified timer-poll per-chunk delivery latency over the real loopback transport (ADR-385 Rule 9) and reports deterministic JSON summary (2.44 ms median vs 140.06 ms at 0.25 s timer poll, 57.4x speedup on macOS arm64)
- [x] #5 Rust (`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`), Python targeted tests + `ruff`, and `./scripts/preflight.sh` pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of ADR-385 Rules 5 (Step 4 multi-destination routing and one-owner route-flip guard) and 9 (Q6 latency measurement).
```

1. Add `LogsUiIntent::SwitchDestination(String)` in `shell-rs/src/logs_view.rs` using `chrome::resolve_destination_shortcut` (parity with `console_view.rs`).
2. Add `shell-rs/src/shell_router.rs` owning `ShellDestination`, `ShellAppState` (`ConsoleViewState` + `LogsViewState`), unified attention-badge composition across destinations, key dispatch, background push reconciliation, and unified rendering.
3. Wire `--live-shell [--start logs|chat] -- <host-cmd>` and `--demo-shell` into `shell-rs/src/main.rs` over one `ShellControlSession`.
4. Add `ConsoleShellRouteGuard` + `build_app_shell_bridge(...)` in `tldw_chatbook/Chat/console_shell_host.py` so a live `TldwCli` host can expose both `logs.*` and `console.*` over one `LogsShellHostBridge` while enforcing ADR-385 Rule 5 (one owner per route; flipped Textual screen polling suppressed while shell owns the route).
5. Add multi-destination Rust unit/loopback tests (`shell-rs/tests/shell_router.rs`, `shell-rs/tests/python_rust_shell_router_loopback.rs`), Python unit + loopback tests (`Tests/Chat/test_console_shell_host_loopback.py`), and `scripts/benchmark_console_q6_latency.py`.
6. Run full Rust, Python, benchmark, preflight, and Carbon review verification; open stacked PR on `#4608`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Fixed canonical Console destination ID (`"console"`, shortcut `ctrl+2`) in `console_view.rs` and `shell_router.rs` to match `shell_contract.json` (previously `"chat"`, which prevented active-tab highlighting and self-switch no-op).
- Added `LogsUiIntent::SwitchDestination(String)` + `render_logs_view_with_attention(...)` in `shell-rs/src/logs_view.rs`.
- Added `shell-rs/src/shell_router.rs` (`NativeDestination`, `ShellAppState`, `ShellUiIntent`, `render_shell_app`) and wired `--demo-shell` / `--live-shell [--start console|logs] -- <host-cmd>` in `shell-rs/src/main.rs` over one authenticated `ShellControlSession`.
- Added `ConsoleShellRouteGuard` (ADR-385 Rule 5 one-owner route-flip policy + rollback) and `AppConsoleShellBridge` (unified `logs.*` + `console.*` + `ServedRelayPublisher` adapter over a real app's `console_runtime`) in `tldw_chatbook/Chat/console_shell_host.py`.
- Added ADR-385 Rule 9 benchmark `scripts/benchmark_console_q6_latency.py` — measured on `Roberts-MacBook-Pro-2.local` (`macOS-26.5.2-arm64`, Python 3.12.11, 8 chunks, 0.25 s unbiased phase-stratified timer poll): **Q6 event-on-append median 2.44 ms (min 1.80 ms, p95 5.72 ms)** vs **timer-poll baseline median 140.06 ms (min 30.58 ms, p95 250.08 ms)** (**57.4x speedup**).
- Addressed all Carbon Round-1 findings (background Console discovery reconciliation while viewing Logs + targeted re-hydration on return, `reset_required` sequence-reset + no-progress backoff preventing `Duration::ZERO` spin, live `logs.changed` error-count badge on Console, `ConsoleShellRouteGuard` alias canonicalization, `AppConsoleShellBridge` single-attachment guard + `buffer_handler` binding + env scrubbing + full rollback on `close()`, and unbiased benchmark stratification).
- Verified `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` (32/32 passed), `ruff`, `pytest` (`test_console_shell_host_loopback.py` + `test_console_q6_protocol.py`: 14/14 passed), and `./scripts/preflight.sh`.
<!-- SECTION:NOTES:END -->
