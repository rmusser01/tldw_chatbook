---
id: task-51261
title: Build Ratatui ACP view and wire ACP into ShellRouter and host bridges
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 07:30'
updated_date: '2026-12-30 16:00'
labels:
  - architecture
  - ratatui
  - acp
  - adr-385
dependencies:
  - task-51260
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **ACP (`Ctrl+0`)** destination, stacked on `#4656` (`arch/acp-service-and-protocol`):

1. **Step 3 — Pure Ratatui ACP view (`shell-rs/src/acp_view.rs`)**:
   - Three-pane workbench (`Agents / Sessions` list, `Active Session / Runtime Ready / Runtime Setup` detail, `Compatibility / Actions` inspector) styled strictly via `$ds-*` `ResolvedPalette` tokens and shared chrome (`render_shell_nav_bar`, `render_shell_footer`), with narrow-width graceful degradation and display-string sanitization.
   - Transient client state only (`AcpViewState`); all ACP process/session truth and lifecycle execution stay in Python's `ACPViewService` (ADR-385 Rule 1).
2. **Step 4 — Unified `ShellRouter`, `tldw-shell` CLI, and Python host bridges**:
   - Add `NativeDestination::Acp` to `shell-rs/src/shell_router.rs` (including `acp_available` fallback to Textual handoff, `follow_in_console` native Console routing, `acp.changed` tracking, and `apply_handoff_return`).
   - Add `--demo-acp` and ACP support in `--demo-shell` / `--live-shell` (`--start acp`) in `shell-rs/src/main.rs`.
   - Wire `acp_handler` + thread-safe highest-revision coalesced `publish_acp_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`, `"acp"` route guard + demo ACP host in `tldw_chatbook/Chat/console_shell_host.py`, and optional `acp_service` + rollback in `tldw_chatbook/Web_Server/external_shell_host.py`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for the ACP destination following the established Logs (`TASK-48351`/`TASK-48352`) and Home (`TASK-51257`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/acp_view.rs` renders the ACP 3-pane workbench cleanly at 110x28, 80x24, and 60x20 using shared `ShellContract` tokens, sanitizes dynamic host strings, and advertises only implemented ADR-299 footer actions.
- [x] `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` integrate `NativeDestination::Acp` (`Ctrl+0`), route accepted `follow_in_console` intents natively to Console, and fall back cleanly to Textual handoff when `acp_available` is `false`.
- [x] `LogsShellHostBridge`, `ConsoleShellRouteGuard`, `console_shell_host.py`, and `AppConsoleShellBridge` serve `acp.*` RPCs, coalesce `acp.changed` by highest revision, and roll back `"acp"` ownership when no `ACPViewService` is wired.
- [x] Rust unit/view/router tests (`shell-rs/tests/acp_view_and_router.rs`), live Python↔Rust loopback test (`shell-rs/tests/python_rust_shell_router_loopback.rs`), Python host-bridge tests (`Tests/ACP/test_acp_shell_host_bridge.py`), `ruff`, `cargo fmt/clippy/test`, diagnostic inventory diff, `./scripts/preflight.sh`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes
- Completed R1 → R2 → R3 `/requesting-code-review` with **Gemini 4 Neon** (`Ready to merge? Yes`, 0 Critical / 0 Important / 0 Minor remaining).
- Verified with `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, full `cargo test --locked` (57 tests across all 13 binaries including all 6 live Python↔Rust loopback tests), `ruff check`, targeted `pytest` (39 passed), and `./scripts/preflight.sh` (`MYPY RATCHET OK`).
