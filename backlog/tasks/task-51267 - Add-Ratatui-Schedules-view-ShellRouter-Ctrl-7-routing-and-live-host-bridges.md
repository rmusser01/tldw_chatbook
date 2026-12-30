---
id: task-51267
title: Add Ratatui Schedules view, ShellRouter Ctrl+7 routing, and live host bridges
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 13:45'
labels:
  - architecture
  - ratatui
  - schedules
  - adr-385
  - adr-250
dependencies:
  - task-51266
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Schedules (`Ctrl+7`)** destination, stacked on `#4671` (`arch/schedules-service-and-protocol`):

1. **Step 3 — Pure Ratatui Schedules view (`shell-rs/src/schedules_view.rs`)**:
   - Build a responsive, keyboard-first Ratatui view (`Split`, `Stacked`, `ListOnly`) rendering Queue, Results, and Conflicts strictly from `SchedulesSnapshotResponse` using generated `ShellContract` `$ds-*` tokens and shared chrome (`render_shell_nav_bar` / `render_shell_footer`).
   - Support view switching (`1`/`2`/`3`), Queue chip cycling (`c`), inline search (`/`), inline quick-create reminder (`n`), pause/enable toggle (`p`/`Space`), manual run (`g`), duplicate (`d`), delete/archive confirmation (`x`), incident acknowledgement (`i`), result review (`m`/`Enter`, `x`), manual sync (`s`), refresh (`r`), inspector scroll, ANSI/OSC/C1 sanitization, `KeyEventKind::Release` & modifier guards, and revision monotonicity.
2. **Step 4 — Unified `ShellRouter` (`Ctrl+7`), `tldw-shell` CLI modes, and live Python host bridges**:
   - Add `NativeDestination::Schedules` (`Ctrl+7`) to `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` (`--demo-schedules`, `--demo-shell --start schedules`, `--live-shell --start schedules`, `CHATBOOK_SHELL_FLIPPED_ROUTES`, Home deep-link `apply_nav_context`, availability fallback to Textual handoff, and coalesced `schedules.changed` reconciliation).
   - Wire `schedules.*` RPCs and coalesced `schedules.changed` push forwarding in `tldw_chatbook/Logs/shell_host_bridge.py`, lazy ephemeral tempdir `ScheduledTasksDB`/`SchedulingService`/`SchedulesViewService` in `tldw_chatbook/Chat/console_shell_host.py`, and lazy `_resolve_app_schedules_service` + `SchedulesViewService.subscribe(...)` push forwarding in `tldw_chatbook/Web_Server/external_shell_host.py`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for the Schedules destination following the established Home, ACP, Plugins, and Kanban (`TASK-51265`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/schedules_view.rs` renders Queue, Results, and Conflicts cleanly across wide/medium/narrow terminal sizes, sanitizes all untrusted strings (CSI/OSC/C1), enforces revision monotonicity, and handles all implemented Schedules commands with ADR-299 footer hints.
- [x] `ShellAppState` (`shell-rs/src/shell_router.rs`) and `tldw-shell` (`shell-rs/src/main.rs`) route `Ctrl+7` to `NativeDestination::Schedules`, support Home deep-links (`task_id`/`view`), fall back to Textual handoff when `schedules_available == false`, and reconcile coalesced `schedules.changed` events.
- [x] `LogsShellHostBridge`, `console_shell_host`, and `AppConsoleShellBridge` (`external_shell_host.py`) serve `schedules.*` RPCs, support `"schedules"` in `ConsoleShellRouteGuard`, lazily resolve app `SchedulesViewService` without eagerly touching SQLite, and forward live `schedules.changed` pushes with highest-revision coalescing.
- [x] Rust view/router tests (`shell-rs/tests/schedules_view_and_router.rs`), live Python↔Rust loopback test (`real_python_host_and_rust_shell_router_drive_live_schedules` in `shell-rs/tests/python_rust_shell_router_loopback.rs`), Python host bridge tests (`Tests/Scheduling/test_schedules_shell_host_bridge.py`), `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- **Step 3 (`shell-rs/src/schedules_view.rs`):** Built pure Ratatui Schedules view (`Split` / `Stacked` / `ListOnly` responsive layouts) rendering Queue, Results, and Conflicts strictly from `SchedulesSnapshotResponse` using generated `$ds-*` tokens and shared chrome (`render_shell_nav_bar`, `render_shell_footer`). Implemented cell-width wrapping/truncation, ANSI CSI/OSC52/C1 sanitization, `KeyEventKind::Release` & `!has_ctrl_or_alt` guards, `Ctrl+C`/`Ctrl+Q` quit across modes, `Esc` focus return (`Inspector -> List`) before `clear_filters`, inline search (`/`), wire-validated quick-create reminder (`n` with >128-byte cron & `cmd.validate()` check), delete confirmation (`x`), dynamic ADR-299 footer hints, and `latest_known_revision` monotonicity.
- **Step 4 (`shell_router.rs`, `main.rs`, and Python host bridges):** Wired `NativeDestination::Schedules` (`Ctrl+7`), Home `apply_nav_context` deep-link routing (`task_id`/`view`), `schedules_available == false` Textual handoff fallback, `--demo-schedules` / `--start schedules` CLI modes, and `CHATBOOK_SHELL_FLIPPED_ROUTES` in `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs`. Added `schedules.*` dispatch and thread-safe highest-revision `schedules.changed` coalescing to `tldw_chatbook/Logs/shell_host_bridge.py`, lazy ephemeral tempdir demo seeding + `--emit-schedules-after-ms` to `tldw_chatbook/Chat/console_shell_host.py`, and lazy `_resolve_app_schedules_service` + `SchedulesViewService.subscribe(...)` push forwarding to `tldw_chatbook/Web_Server/external_shell_host.py`.
- **Verification:** `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, full `cargo test --locked` (`19` binaries / `88` tests passing including `schedules_view_and_router` 5/5 and all 9 live Python↔Rust loopback tests including `real_python_host_and_rust_shell_router_drive_live_schedules`), `ruff check` (0 issues), `mypy --config-file pyproject.toml` on all 3 touched Python bridge files (0 issues), `scripts/check_persistent_diagnostic_inventory.py --diff` (no drift), and `pytest` (`7/7` `test_schedules_shell_host_bridge.py` + `5/5` `test_schedules_view_service_and_protocol.py` + `231/231` Architecture layer/size ratchet tests).
- **Code Review:** Passed **Gemini 4 Neon** `/requesting-code-review` Round 2 (`Ready to merge? Yes`, 0 Critical, 0 Important; all 5 Important + 6 Minor R1 findings fixed and regression-tested in `a716bff87f`).
