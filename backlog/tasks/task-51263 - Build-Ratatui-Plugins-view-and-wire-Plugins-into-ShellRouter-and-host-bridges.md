---
id: task-51263
title: Build Ratatui Plugins view and wire Plugins into ShellRouter and host bridges
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 17:20'
labels:
  - architecture
  - ratatui
  - plugins
  - adr-385
dependencies:
  - task-51262
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Plugins (`F8`)** destination, stacked on `#4663` (`arch/plugins-service-and-protocol`):

1. **Step 3 — Pure Ratatui Plugins view (`shell-rs/src/plugins_view.rs`)**:
   - Two-pane workbench (`List` with `1 Installed / 2 Browse / 3 Marketplaces` mode bar, interactive `/` search filter, rows + badges, pagination; `Detail` with inline action bar, untrusted literal `detail_text`, and `readme_text`) styled strictly via `$ds-*` `ResolvedPalette` tokens and shared chrome (`render_shell_nav_bar`, `render_shell_footer`).
   - Responsive `PluginsLayoutMode` (`TwoPane` / `Stacked` / `ListOnly`), visible-pane `Tab`/`BackTab` cycling + resize focus snap, wrapped visual-line scroll clamping, ANSI/control sanitization, inline disabled-action guidance, and honest <=80-col ADR-299 footer hints.
   - Transient client state only (`PluginsViewState`); all plugin authority, workspace scope, catalog cache, and README reads stay in Python's `PluginsViewService` (ADR-385 Rule 1).
2. **Step 4 — Unified `ShellRouter`, `tldw-shell` CLI, and Python host bridges**:
   - Add `NativeDestination::Plugins` (`F8`) to `shell-rs/src/shell_router.rs` (including `plugins_available` fallback to Textual handoff, `plugins.changed` tracking, and `apply_handoff_return`).
   - Add `--demo-plugins`, `--start plugins`, `probe_optional_plugins`, and unconditional `CHATBOOK_SHELL_FLIPPED_ROUTES="home,acp,plugins,chat,logs"` in `shell-rs/src/main.rs`.
   - Wire `plugins_handler` + thread-safe highest-revision coalesced `publish_plugins_changed` in `tldw_chatbook/Logs/shell_host_bridge.py`, `"plugins"` route guard + demo Plugins host (`--emit-plugins-after-ms`) in `tldw_chatbook/Chat/console_shell_host.py`, and lazy optional `plugins_service` + rollback in `tldw_chatbook/Web_Server/external_shell_host.py`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for the Plugins destination following the established Logs, Home (`TASK-51257`), and ACP (`TASK-51261`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/plugins_view.rs` renders the Plugins workbench cleanly at 110x28, 80x24, 60x20, and tiny terminals using shared `ShellContract` tokens, supports `/` search editing, sanitizes untrusted strings, and advertises only implemented <=80-col ADR-299 footer actions.
- [x] `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` integrate `NativeDestination::Plugins` (`F8`), reconcile `plugins.changed`, and fall back cleanly to Textual handoff when `plugins_available` is `false`.
- [x] `LogsShellHostBridge`, `ConsoleShellRouteGuard`, `console_shell_host.py`, and `AppConsoleShellBridge` serve `plugins.*` RPCs, coalesce `plugins.changed` by highest revision, keep app plugin service resolution lazy, and roll back `"plugins"` ownership when no `PluginsViewService` is wired.
- [x] Rust unit/view/router tests (`shell-rs/tests/plugins_view_and_router.rs`), live Python↔Rust loopback test (`shell-rs/tests/python_rust_shell_router_loopback.rs`), Python host-bridge tests (`Tests/Plugins/test_plugins_shell_host_bridge.py`), `ruff`, `cargo fmt/clippy/test`, diagnostic inventory diff, `mypy_gate.py`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- Implemented `shell-rs/src/plugins_view.rs` with responsive `TwoPane`/`Stacked`/`ListOnly` layout, wrapped visual-line scroll tracking (`list_scroll` + `detail_scroll`), interactive `/` search editing (without shadowing global shell hotkeys per ADR-299), authoritative query display, `MAX_PLUGINS_PAGE` guard, multi-line ANSI/C1/OSC52 sanitization, and <=80-col ADR-299 footer hints.
- Wired `NativeDestination::Plugins` (`F8`) into `shell-rs/src/shell_router.rs` and `shell-rs/src/main.rs` (`--demo-plugins`, `--start plugins`, `probe_optional_plugins`, `CHATBOOK_SHELL_FLIPPED_ROUTES="home,acp,plugins,chat,logs"`, and `immediate_re_handoff` skip).
- Wired `plugins.*` host RPCs, highest-revision coalesced `plugins.changed`, lazy `_resolve_app_plugins_service`, and deferred route rollback across `tldw_chatbook/Logs/shell_host_bridge.py`, `tldw_chatbook/Chat/console_shell_host.py`, and `tldw_chatbook/Web_Server/external_shell_host.py`.
- Verified: `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked` (15 binaries / 66 tests including 7 live Python↔Rust loopback tests), `ruff`, `Tests/lint/mypy_gate.py` (`MYPY RATCHET OK`), `scripts/check_persistent_diagnostic_inventory.py --diff` (no drift), 30 targeted Python pytest tests, and **Gemini 4 Neon** R1→R2 review (`Ready to merge? Yes`, 0 remaining issues).
