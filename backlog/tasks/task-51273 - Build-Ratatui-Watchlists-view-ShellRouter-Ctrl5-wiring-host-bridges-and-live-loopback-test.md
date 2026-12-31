---
id: task-51273
title: Build Ratatui Watchlists view, ShellRouter Ctrl+5 wiring, host bridges, and live loopback test
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 23:03'
updated_date: '2026-12-31 16:40'
labels:
  - architecture
  - ratatui
  - watchlists
  - adr-385
  - adr-250
dependencies:
  - task-51272
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Watchlists (`Ctrl+5`, route `watchlists_collections`, legacy aliases `subscriptions`/`subscription`)** destination, stacked on `#4695` (`arch/watchlists-service-and-protocol`):

1. **Step 3 — Pure Ratatui `WatchlistsView` (`shell-rs/src/watchlists_view.rs`)**:
   - Renders all 7 Watchlists sections (`items`, `sources`, `runs`, `rules`, `notifications`, `artifacts`, `overview`) strictly from `WatchlistsSnapshotResponse` using generated `ShellContract` `$ds-*` tokens and shared chrome (`render_shell_nav_bar`, `render_shell_footer`).
   - Owns only transient UI state (pane focus, wrapped inspector scroll clamping, inspector toggle, inline modals for filter/search, create/edit source, create/rename watchlist, create alert rule, confirm delete source/watchlist/rule/notification, and transient notices); all durable state lives in Python's `WatchlistsViewService` (ADR-385 Rule 1).
   - Follows ADR-299 keybinding and footer-hint conventions: single-letter htop-style actions, zero terminal-convention shadows (`Ctrl+C/V/X/S/D/Z/A/R/W`), `KeyEventKind::Release` ignored, `Ctrl`/`Alt` guards on plain-letter actions, footer hints only advertising currently actionable commands, and strict UTF-8 byte-length bounds matching `watchlists_protocol.rs` on every modal input.
   - Sanitizes all host-supplied display text (C0/DEL/C1/ANSI/OSC) before rendering; adapts cleanly across wide (`Split`), medium (`Stacked`), and narrow (`MainOnly`) terminals.
2. **Step 4 — `ShellRouter` (`Ctrl+5`), CLI `--demo-watchlists` / `--start watchlists`, Python host bridges & live loopback test**:
   - Add `NativeDestination::Watchlists` (`watchlists_collections`) to `shell-rs/src/shell_router.rs` with `Ctrl+5` routing, availability fallback (`watchlists_available` -> `ShellHandoff`), Home deep-link routing (`watchlists_collections`/`subscriptions`/`subscription`), modal reset on destination switch, and `--demo-watchlists` / `--start watchlists|watchlists_collections` in `shell-rs/src/main.rs`.
   - Wire `watchlists_handler` + latest-wins highest-revision coalesced `publish_watchlists_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`, `watchlists_collections` route guard + standalone host runner in `tldw_chatbook/Chat/console_shell_host.py`, and unified `AppConsoleShellBridge` subscription/teardown + route rollback when `watchlists_service is None` in `tldw_chatbook/Web_Server/external_shell_host.py`.
   - Add Rust view/router unit tests (`shell-rs/tests/watchlists_view_and_router.rs`), Python host bridge tests (`Tests/Subscriptions/test_watchlists_shell_host_bridge.py`), and a live Python↔Rust loopback test in `shell-rs/tests/python_rust_shell_router_loopback.rs`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for Watchlists following the established Home (`TASK-51257`), ACP (`TASK-51261`), Plugins (`TASK-51263`), Kanban (`TASK-51265`), Schedules (`TASK-51267`), Workflows (`TASK-51269`), and Calendar (`TASK-51271`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/watchlists_view.rs` renders all 7 Watchlists sections cleanly across split/stacked/narrow layouts using `ShellContract` tokens, enforces ADR-299 keybindings/footer hints, UTF-8 byte-length modal bounds, wrapped scroll clamping, revision monotonicity, and ANSI/OSC/C1 sanitization.
- [x] `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` wire `NativeDestination::Watchlists` (`Ctrl+5`, `watchlists_collections`, `--demo-watchlists`, `--start watchlists|watchlists_collections`), availability fallback to `ShellHandoff`, Home deep-link routing, and live event/reconcile scheduling.
- [x] `tldw_chatbook/Logs/shell_host_bridge.py`, `tldw_chatbook/Chat/console_shell_host.py`, and `tldw_chatbook/Web_Server/external_shell_host.py` wire `watchlists.*` RPC dispatch, coalesced `watchlists.changed` push events, route-guard ownership/rollback, and clean `aclose()` teardown.
- [x] `shell-rs/tests/watchlists_view_and_router.rs`, `Tests/Subscriptions/test_watchlists_shell_host_bridge.py`, and `shell-rs/tests/python_rust_shell_router_loopback.rs` pass alongside `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review`.
<!-- AC:END -->

## Implementation Notes

Implemented ADR-385 Rule 5 Steps 3 & 4 for Watchlists (`Ctrl+5`, route `watchlists_collections`, legacy aliases `subscriptions`/`subscription`) on `arch/watchlists-ratatui-view` (stacked on `#4695` `arch/watchlists-service-and-protocol`):

- **Ratatui View (`shell-rs/src/watchlists_view.rs`, `shell-rs/src/lib.rs`)**:
  - Renders all 7 Watchlists sections (`items`, `sources`, `runs`, `rules`, `notifications`, `artifacts`, `overview`) strictly from `WatchlistsSnapshotResponse` via `ShellContract` `$ds-*` tokens and shared shell chrome (`render_shell_nav_bar`, `render_shell_footer`).
  - Responsive `Split` / `Stacked` / `MainOnly` layouts, word-boundary + wide-Unicode `wrapped_line_count` scroll clamping (`inner_height == 0` guarded), ANSI/OSC/C1 display sanitization, monotonic `last_applied_revision` / `latest_known_revision` reconcile tracking, and per-field tail-windowed modal rendering with vertical modal priority in tight terminals.
  - ADR-299 keybindings and truthful footer hints: global `quit` (`Ctrl+Q`) and destination hotkeys checked ahead of modals; `Ctrl+C` cancels open modals or quits in `Normal` mode; `KeyEventKind::Release` ignored; `Ctrl`/`Alt` guards on plain-letter actions and modal keys; `F6` + `Tab` pane switching; destructive confirmation modals for deleting sources, deleting rules, and dismissing notifications; strict UTF-8 byte-length modal bounds matching `watchlists_protocol.rs`; modal reconciliation across section/target/capability/backend transitions.
- **Router & CLI (`shell-rs/src/shell_router.rs`, `shell-rs/src/main.rs`)**:
  - Added `NativeDestination::Watchlists` (`Ctrl+5`, `watchlists_collections`) with `watchlists_available` fallback to `ShellHandoff`, normalized Home deep-link routing (`watchlists_collections`/`subscriptions`/`subscription`, `section` including `"briefings"` -> `"artifacts"`, `backend`), modal reset on destination switch / `UnmigratedDestination` / `apply_handoff_return`, and `--demo-watchlists` / `--start watchlists|watchlists_collections|subscriptions|subscription`.
- **Python Host Bridges (`tldw_chatbook/Logs/shell_host_bridge.py`, `tldw_chatbook/Chat/console_shell_host.py`, `tldw_chatbook/Web_Server/external_shell_host.py`)**:
  - Wired `watchlists.*` RPC dispatch and highest-revision coalesced `publish_watchlists_changed` push events in `LogsShellHostBridge`.
  - Added `watchlists_collections` + legacy aliases to `ConsoleShellRouteGuard`, profile-free in-memory `_build_demo_watchlists_service` with exception-safe DB teardown, and standalone host startup.
  - Wired lazy `_resolve_app_watchlists_service` (never eagerly opening SQLite), `AppConsoleShellBridge` subscription/teardown, and route rollback when `watchlists_service is None`.
- **Verification & Review**:
  - `cargo fmt --check` & `cargo clippy --all-targets --locked -- -D warnings`: clean
  - `cargo test --locked`: 25/25 Rust test binaries passed (incl. 6/6 `watchlists_view_and_router`, 4/4 `watchlists_protocol_fixtures`, 12/12 `transport_loopback`)
  - Live Python↔Rust loopback `real_python_host_and_rust_shell_router_drive_live_watchlists`: passed (2.92s)
  - `pytest -q Tests/Architecture/test_layer_direction.py Tests/Architecture/test_module_size_ratchet.py Tests/Subscriptions/test_watchlists_shell_host_bridge.py Tests/Subscriptions/test_watchlists_view_service_and_protocol.py`: 245 passed
  - `ruff check` + `mypy`: 0 issues
  - `scripts/check_persistent_diagnostic_inventory.py --diff`: no drift
  - **Gemini 4 Neon** `/requesting-code-review`: Round 1 (1 Critical, 6 Important, 3 Minor) all resolved in `3a29620535`; Round 2 **Ready to merge? Yes** (0 Critical, 0 Important, 0 Minor).
