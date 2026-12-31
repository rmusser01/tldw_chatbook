---
id: task-51275
title: Build Ratatui Writing view, ShellRouter F10 wiring, host bridges, and live loopback test
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-31 17:54'
labels:
  - architecture
  - ratatui
  - writing
  - adr-385
  - adr-250
dependencies:
  - task-51274
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Writing (`F10`, route `writing`)** destination, stacked on `#4702` (`arch/writing-service-and-protocol`):

1. **Step 3 — Pure Ratatui `WritingView` (`shell-rs/src/writing_view.rs`)**:
   - Renders all 4 Writing sections (`outline`, `story_bible`, `versions`, `trash`) plus active scene prose in Quiet (`ProseOnly`) and Workbench (`Split`/`Stacked`/`MainOnly`) modes strictly from `WritingSnapshotResponse` via `ShellContract` `$ds-*` tokens and shared chrome (`render_shell_nav_bar`, `render_shell_footer`).
   - Owns only transient UI state (pane focus, word-wrapped + wide-Unicode prose scroll clamping, inline modals with strict UTF-8 byte bounds, destructive confirmations, and transient notices); all durable state lives in Python's `WritingViewService` (ADR-385 Rule 1).
   - Follows ADR-299 keybinding and footer-hint conventions: global `quit` (`Ctrl+Q`) and destination hotkeys evaluated ahead of modals, `Ctrl+C` modal cancel / quit, `KeyEventKind::Release` ignored, `Ctrl`/`Alt` guards, `F6` + `Tab` pane focus, truthful capability-gated footer hints, monotonic revision/reconcile tracking, and full ANSI/OSC/C1 sanitization.
2. **Step 4 — `ShellRouter` (`F10`), CLI `--demo-writing` / `--start writing`, Python host bridges & live loopback test**:
   - Add `NativeDestination::Writing` (`writing`) to `shell-rs/src/shell_router.rs` with `F10` routing, `writing_available` fallback to `ShellHandoff`, normalized Home deep-link routing (`writing`), modal reset on switch/handoff return, and `--demo-writing` / `--start writing` in `shell-rs/src/main.rs`.
   - Wire `writing_handler` + highest-revision coalesced `publish_writing_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`, `writing` route guard + profile-free in-memory `_build_demo_writing_service` in `tldw_chatbook/Chat/console_shell_host.py`, and lazy `_resolve_app_writing_service` + `AppConsoleShellBridge` subscription/rollback in `tldw_chatbook/Web_Server/external_shell_host.py`.
   - Add Rust view/router tests (`shell-rs/tests/writing_view_and_router.rs`), Python bridge tests (`Tests/Writing/test_writing_shell_host_bridge.py`), and a live Python↔Rust loopback test in `shell-rs/tests/python_rust_shell_router_loopback.rs`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for Writing (`F10`), following the established Home, ACP, Plugins, Kanban, Schedules, Workflows, Calendar, and Watchlists slices.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `shell-rs/src/writing_view.rs` renders Quiet and Workbench modes and all 4 Writing sections cleanly across wide/medium/narrow layouts using `ShellContract` tokens, enforcing ADR-299 keybindings/footer hints, UTF-8 byte-length modal bounds, wrapped scroll clamping, revision monotonicity, modal reconciliation, and ANSI/OSC/C1 sanitization.
- [ ] `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` wire `NativeDestination::Writing` (`F10`, `writing`, `--demo-writing`, `--start writing`), availability fallback to `ShellHandoff`, normalized Home deep-link routing, and live event/reconcile scheduling.
- [ ] `tldw_chatbook/Logs/shell_host_bridge.py`, `tldw_chatbook/Chat/console_shell_host.py`, and `tldw_chatbook/Web_Server/external_shell_host.py` wire `writing.*` RPC dispatch, coalesced `writing.changed` push events, route-guard ownership/rollback, and exception-safe teardown.
- [ ] `shell-rs/tests/writing_view_and_router.rs`, `Tests/Writing/test_writing_shell_host_bridge.py`, and `shell-rs/tests/python_rust_shell_router_loopback.rs` pass alongside `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `test_private_sqlite_inventory.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review`.
<!-- AC:END -->

## Implementation Notes

Pending implementation.
