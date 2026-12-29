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
- Added Unix-only `libc = "0.2"` (already locked at `0.2.192` in `shell-rs/Cargo.lock`) and implemented async-signal-safe `SIGHUP`/`SIGTERM`/`SIGCONT` handlers, `EINTR`-safe `event::poll`/`event::read`, `SIGTTOU`-safe `restore_terminal_safely()`, and `CHATBOOK_SHELL_PID` + `CHATBOOK_SHELL_START_HIDDEN=1` propagation in `shell-rs/src/main.rs`.
- Added real POSIX PTY handoff & signal suite in `Tests/Logs/test_posix_shell_handoff_and_signals.py` (`3/3` passing on macOS: exact `termios` preservation across burst arrow escapes + quit, `SIGWINCH` + `SIGCONT` + raw `Ctrl+C` clean exit, and `SIGHUP` exit `129` with zero orphan Python host children).
- Added repeatable ADR-385 Rule 9 Logs baseline harness in `scripts/terminal_qualification/measure_logs_rule9_baseline.py`.
- Measured ADR-385 Rule 9 baseline on `macOS-26.5.2-arm64-arm-64bit` (Python 3.12.11, 5 runs, 500 records):
  - `initial_render`: Textual `65.554 ms` vs Shell Bridge `3.477 ms` (`18.85x` faster, PASS)
  - `level_errors`: Textual `63.459 ms` vs Shell Bridge `1.328 ms` (`47.79x` faster, PASS)
  - `level_all`: Textual `23.001 ms` vs Shell Bridge `2.574 ms` (`8.94x` faster, PASS)
  - `filter_apply`: Textual `22.405 ms` vs Shell Bridge `0.836 ms` (`26.80x` faster, PASS)
  - `filter_clear`: Textual `22.729 ms` vs Shell Bridge `2.415 ms` (`9.41x` faster, PASS)
  - `pause_toggle`: Textual `42.061 ms` vs Shell Bridge `2.547 ms` (`16.51x` faster, PASS)
  - `copy_visible`: Textual `21.765 ms` vs Shell Bridge `0.530 ms` (`41.07x` faster, PASS)
<!-- SECTION:NOTES:END -->
