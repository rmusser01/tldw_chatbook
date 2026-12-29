---
id: TASK-51249
title: Implement ADR-385 Gate 5 POSIX shell handoff signals and Rule 9 Logs baseline
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-28 16:15'
updated_date: '2026-12-28 16:22'
labels:
  - architecture
  - ratatui
  - handoff
  - performance
dependencies:
  - TASK-51219
  - TASK-51248
priority: high
references:
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - shell-rs/src/main.rs
  - shell-rs/Cargo.toml
  - Tests/Logs/test_posix_shell_handoff_and_signals.py
  - scripts/terminal_qualification/measure_logs_rule9_baseline.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements ADR-385 Rule 6 Gate 5 POSIX signal/handoff hardening and Rule 9 Logs latency baseline verification: installs async-signal-safe `SIGHUP`/`SIGTERM`/`SIGCONT` handlers and `SIGTTOU`-safe `restore_terminal_safely()` in `shell-rs`, passes `CHATBOOK_SHELL_PID` and `CHATBOOK_SHELL_START_HIDDEN=1` to spawned host children, verifies real macOS/Linux PTY termios preservation, `SIGWINCH`, `SIGCONT`, `SIGHUP` orphan-free shutdown, burst escape sequences, and raw `Ctrl+C` in `Tests/Logs/test_posix_shell_handoff_and_signals.py`, and records reproducible Rule 9 wall-clock Logs latency numbers comparing Textual `LogsWindow` against the live protocol v3 shell bridge.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `shell-rs` installs POSIX `SIGHUP`/`SIGTERM`/`SIGCONT` handlers, guards `ratatui::restore()` against background `SIGTTOU`, and forwards `CHATBOOK_SHELL_PID` + `CHATBOOK_SHELL_START_HIDDEN=1` to spawned host children
- [x] #2 Real POSIX PTY tests (`Tests/Logs/test_posix_shell_handoff_and_signals.py`) verify exact termios preservation, `SIGWINCH` resize, `SIGCONT` redraw, `SIGHUP` graceful shutdown with zero orphan Python host children, burst escape sequences, and raw `Ctrl+C` exit
- [x] #3 Repeatable ADR-385 Rule 9 baseline harness (`scripts/terminal_qualification/measure_logs_rule9_baseline.py`) measures identical Logs actions on Textual `LogsWindow` vs the live shell bridge and records machine-named results in Implementation Notes
- [x] #4 `cargo fmt`, `cargo clippy --locked`, `cargo test --locked`, `ruff`, pytest, and `./scripts/preflight.sh` pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md (existing ADR)
Reason: Direct implementation of accepted ADR-385 Rule 6 Gate 5 (POSIX signal/handoff verification) and Rule 9 (wall-clock Logs latency baseline).
```

1. Add Unix-only `libc = "0.2"` (already locked in `Cargo.lock`) to `shell-rs/Cargo.toml` and wire async-signal-safe `SIGHUP`/`SIGTERM`/`SIGCONT` + `SIGTTOU`-safe `restore_terminal_safely()` + `CHATBOOK_SHELL_PID`/`CHATBOOK_SHELL_START_HIDDEN` into `shell-rs/src/main.rs`.
2. Add real macOS/Linux PTY handoff & signal tests in `Tests/Logs/test_posix_shell_handoff_and_signals.py`.
3. Add repeatable Rule 9 wall-clock baseline harness in `scripts/terminal_qualification/measure_logs_rule9_baseline.py` and run it on macOS to record actual measured numbers.
4. Verify Rust (`cargo fmt/clippy/test --locked`), Python (`ruff`, pytest), and `./scripts/preflight.sh`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Added Unix-only `libc = "0.2"` (already locked at `0.2.192` in `shell-rs/Cargo.lock`) and implemented async-signal-safe `SIGHUP`/`SIGTERM`/`SIGCONT` handlers, `EINTR`-safe `event::poll`/`event::read`/`try_accept_once`, `sigaction`-based `SIGTTOU`-safe `restore_terminal_safely()`, `Drop for ShellControlSession` (TCP `Shutdown::Both` so host sees immediate EOF), pre-attach graceful signaling + `HOST_SHUTDOWN_GRACE` (120 s), `--demo` signal exit codes (`128 + sig`), and `CHATBOOK_SHELL_PID` + `CHATBOOK_SHELL_START_HIDDEN=1` propagation in `shell-rs/src/main.rs` & `shell-rs/src/transport.rs`.
- Added real POSIX PTY handoff & signal suite in `Tests/Logs/test_posix_shell_handoff_and_signals.py` (`5/5` passing on macOS: exact full `termios` including `c_cc` preservation across burst arrow escapes + quit, isolated `SIGWINCH` + isolated `SIGCONT` + raw `Ctrl+C` clean exit, parametrized `SIGHUP`/`SIGTERM` exit `128 + sig` + `CHATBOOK_SHELL_*` env assertions + zero orphan Python host children, and real `TIOCSCTTY` + `tcsetpgrp` background process-group `SIGTTOU` restore).
- Added parity-verified ADR-385 Rule 9 Logs baseline harness in `scripts/terminal_qualification/measure_logs_rule9_baseline.py` (seeded via `LogsWindow.load_from_app()`, driving `#logs-filter-text` `Input.value`, matched `persist=False`, asserting identical rendered/copy counts across both arms).
- Measured parity-verified ADR-385 Rule 9 baseline on `macOS-26.5.2-arm64-arm-64bit` (Python 3.12.11, 5 runs, 500 records):
  - `initial_render` (500 rows): Textual `83.459 ms` vs Host Bridge RPC `2.516 ms` (`33.17x` faster, PASS)
  - `level_errors` (100 rows): Textual `50.386 ms` vs Host Bridge RPC `0.822 ms` (`61.30x` faster, PASS)
  - `level_all` (500 rows): Textual `75.276 ms` vs Host Bridge RPC `2.152 ms` (`34.98x` faster, PASS)
  - `filter_apply` (38 rows): Textual `28.901 ms` vs Host Bridge RPC `0.720 ms` (`40.14x` faster, PASS)
  - `filter_clear` (500 rows): Textual `71.483 ms` vs Host Bridge RPC `2.280 ms` (`31.35x` faster, PASS)
  - `pause_toggle` (paused=1): Textual `23.158 ms` vs Host Bridge RPC `2.378 ms` (`9.74x` faster, PASS)
  - `copy_visible` (34,325 chars): Textual `21.877 ms` vs Host Bridge RPC `0.541 ms` (`40.44x` faster, PASS)
  - (Note: ratatui `shell-rs` `TestBackend` frame render is < 1 ms per frame in `cargo test --locked`.)
<!-- SECTION:NOTES:END -->
