---
id: task-51265
title: Build Ratatui Kanban view and wire Kanban into ShellRouter and host bridges
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-30 18:59'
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
- [ ] `shell-rs/src/kanban_view.rs` renders the multi-column Kanban board and card inspector cleanly at 110x28, 80x24, 60x20, and tiny terminals using shared `ShellContract` tokens, supports keyboard navigation/filtering/board switching/mutations, sanitizes untrusted multi-line strings, preserves global ADR-299 hotkeys during text input, and fits `<=80`-col footer hints.
- [ ] `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` integrate `NativeDestination::Kanban` (`F9`), route Home→Kanban deep-links natively, reconcile `kanban.changed`, skip `KanbanSnapshot` during `immediate_re_handoff`, and fall back to Textual handoff when `kanban_available` is `false`.
- [ ] `LogsShellHostBridge`, `ConsoleShellRouteGuard`, `console_shell_host.py`, and `AppConsoleShellBridge` serve `kanban.*` RPCs, coalesce `kanban.changed` by highest revision, keep app Kanban catalog resolution lazy, and roll back `"kanban"` ownership when no `KanbanViewService` is wired.
- [ ] Rust view/router tests (`shell-rs/tests/kanban_view_and_router.rs`), live Python↔Rust loopback test (`shell-rs/tests/python_rust_shell_router_loopback.rs`), Python host-bridge tests (`Tests/Kanban/test_kanban_shell_host_bridge.py`), `ruff`, `cargo fmt/clippy/test`, diagnostic inventory diff, `mypy_gate.py`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->
