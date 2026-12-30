---
id: task-51265
title: Build Ratatui Kanban view and wire Kanban into ShellRouter and host bridges
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 18:59'
updated_date: '2026-12-30 19:39'
labels:
  - architecture
  - ratatui
  - kanban
  - adr-385
dependencies:
  - task-51264
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Kanban (`F9`)** destination, stacked on `#4666` (`arch/kanban-service-and-protocol`):

1. **Step 3 — Pure Ratatui Kanban view (`shell-rs/src/kanban_view.rs`)**:
   - Keyboard-first multi-column board + card detail inspector styled strictly via `$ds-*` `ResolvedPalette` tokens and shared chrome (`render_shell_nav_bar`, `render_shell_footer`).
   - Responsive `KanbanLayoutMode` (`BoardAndInspector` / `Stacked` / `BoardOnly`), horizontal column windowing keeping the selected column visible, per-column wrapped visual-line scroll tracking and inspector scroll clamping, resize focus snapping, inline `/` filter bar (displaying authoritative `snapshot.filter_text` when not editing and preserving global ADR-299 shell hotkeys), inline `b` board switcher, inline `n` quick-create / empty-store bootstrap, `H`/`L` move card across columns, `K`/`J` reorder within column, `x`/`Space` checklist toggle, `a`/`d` archive/delete confirmation, multi-line ANSI/C1/OSC52 sanitization, and honest `<=80`-col ADR-299 footer hints.
2. **Step 4 — Unified `ShellRouter`, `tldw-shell` CLI, and Python host bridges**:
   - Add `NativeDestination::Kanban` (`F9`) to `shell-rs/src/shell_router.rs` (including `kanban_available` fallback to Textual handoff, `kanban.changed` tracking, `apply_handoff_return`, and native Home→Kanban deep-link routing via `kanban_board_key`/`kanban_column`/`kanban_card_id`).
   - Add `--demo-kanban`, `--start kanban`, `probe_optional_kanban`, `immediate_re_handoff` skip for `KanbanSnapshot`, and `CHATBOOK_SHELL_FLIPPED_ROUTES="home,acp,plugins,kanban,chat,logs"` in `shell-rs/src/main.rs`.
   - Wire `kanban_handler` + thread-safe highest-revision coalesced `publish_kanban_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`, `"kanban"` route guard + demo Kanban host (`--emit-kanban-after-ms`) in `tldw_chatbook/Chat/console_shell_host.py`, and lazy optional `_resolve_app_kanban_service` + deferred `rollback_route("kanban")` in `tldw_chatbook/Web_Server/external_shell_host.py`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for the Kanban destination following the established Logs, Home (`TASK-51257`), ACP (`TASK-51261`), and Plugins (`TASK-51263`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/kanban_view.rs` renders the multi-column Kanban board and card inspector cleanly at 110x28, 80x24, 60x20, and tiny terminals using shared `ShellContract` tokens, supports keyboard navigation/filtering/board switching/mutations, sanitizes untrusted multi-line strings, preserves global ADR-299 hotkeys during text input, and fits `<=80`-col footer hints.
- [x] `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` integrate `NativeDestination::Kanban` (`F9`), route Home→Kanban deep-links natively, reconcile `kanban.changed`, skip `KanbanSnapshot` during `immediate_re_handoff`, and fall back to Textual handoff when `kanban_available` is `false`.
- [x] `LogsShellHostBridge`, `ConsoleShellRouteGuard`, `console_shell_host.py`, and `AppConsoleShellBridge` serve `kanban.*` RPCs, coalesce `kanban.changed` by highest revision, keep app Kanban catalog resolution lazy, and roll back `"kanban"` ownership when no `KanbanViewService` is wired.
- [x] Rust view/router tests (`shell-rs/tests/kanban_view_and_router.rs`), live Python↔Rust loopback test (`shell-rs/tests/python_rust_shell_router_loopback.rs`), Python host-bridge tests (`Tests/Kanban/test_kanban_shell_host_bridge.py`), `ruff`, `cargo fmt/clippy/test`, diagnostic inventory diff, `mypy_gate.py`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- Built pure Ratatui `shell-rs/src/kanban_view.rs` with responsive `KanbanLayoutMode` (`BoardAndInspector` / `Stacked` / `BoardOnly`), horizontal column windowing, word-aware wrapped visual-line scrolling with oversized-card pin, inspector checklist auto-scroll, inline `/` filter, windowed `b` board switcher, `n` quick-create / empty-store bootstrap, `H`/`L` move, `K`/`J` reorder, `x`/`Space` checklist toggle, `a`/`d` archive/delete confirmation, `KeyEventKind::Release` + modifier guards, `latest_known_revision` monotonic reconciliation, ANSI/OSC52/C1 sanitization, and ADR-299 context-truthful `<=80`-col footer hints.
- Integrated `NativeDestination::Kanban` (`F9`) into `shell-rs/src/shell_router.rs` (including native Home→Kanban deep-links via `kanban_board_key`/`kanban_column`/`kanban_card_id`, `kanban_available` Textual fallback, and `apply_handoff_return`) and `shell-rs/src/main.rs` (`--demo-kanban`, `--start kanban`, `probe_optional_kanban`, `ReconcileSchedule.kanban`, `immediate_re_handoff` skip for `KanbanSnapshot`, `CHATBOOK_SHELL_FLIPPED_ROUTES="home,acp,plugins,kanban,chat,logs"`).
- Wired Python host bridges: `LogsShellHostBridge` (`kanban_handler` + highest-revision coalesced `publish_kanban_changed` + `authority_unavailable` fallback), `console_shell_host.py` (lazy ephemeral tempdir `LocalKanbanService` demo + `--emit-kanban-after-ms`), and `AppConsoleShellBridge` (lazy `_resolve_app_kanban_service`, deferred `rollback_route("kanban")`, and live `KanbanViewService.subscribe(...)` push forwarding with `close()` unsubscribe).
- Passed **Gemini 4 Neon** `/requesting-code-review` R2 (`Ready to merge? Yes`, 0 Critical, 0 Important) after addressing all R1 findings in `98a903277d`.
- Verified green: `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, full `cargo test --locked` (17 binaries / 77 tests including all 8 live Python↔Rust loopback tests), `ruff`, `mypy_gate.py` (`MYPY RATCHET OK`), `check_persistent_diagnostic_inventory.py --diff` (`no drift`), and 243/243 targeted Python tests (`test_kanban_shell_host_bridge.py`, `test_console_shell_host_loopback.py`, `test_layer_direction.py`, `test_module_size_ratchet.py`).
