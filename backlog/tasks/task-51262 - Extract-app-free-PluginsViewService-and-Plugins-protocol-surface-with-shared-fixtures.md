---
id: task-51262
title: Extract app-free PluginsViewService and Plugins protocol surface with shared fixtures
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 16:05'
updated_date: '2026-12-30 16:42'
labels:
  - architecture
  - ratatui
  - plugins
  - adr-250
  - adr-385
dependencies:
  - task-51261
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** (and **ADR-250**) for the **Plugins (`F8`)** destination, stacked on `#4659` (`arch/acp-ratatui-view`):

1. **Step 1 — App-free, Textual-free `PluginsViewService` (`tldw_chatbook/Plugins/plugins_view_service.py`)**:
   - Canonicalize pure browse state (`PluginBrowseState`, `accept_response`), untrusted literal display/details formatting (`display_text`, `installed_details`, `source_details`, `entry_details`), row identity/label projection, scope formatting, status derivation, and action availability into `tldw_chatbook/Plugins/plugins_view_service.py` (zero `textual`/`UI.*`/`Widgets.*`/`rich`/`app` imports).
   - Keep `tldw_chatbook/UI/Plugins_Modules/{browse_state,details}.py` as thin compatibility re-exports.
   - Expose async callback-driven `PluginsViewService` with monotonic content-fingerprint `revision`, workspace-change stale-result refusal on async README/source refresh, and `from_source_service(...)` factory.
   - Delegate pure derivation in `tldw_chatbook/UI/Screens/plugins_screen.py` to `PluginsViewService` / shared helpers while preserving all pinned Textual methods (`_load`, `_publish`, `_status`, `_render_details`), lazy service initialization, and modal flows.
2. **Step 2 — Strict v3 `plugins.*` protocol + shared golden fixtures + 1:1 Rust decoder/transport**:
   - Register `plugins.snapshot.{request,response}`, `plugins.command.{request,response}`, and coalescable `plugins.changed` (+ `CanvasControlClient.send_plugins_changed_event`) in `tldw_chatbook/Canvas/control_protocol.py`.
   - Implement `tldw_chatbook/Plugins/protocol.py` (`PluginsProtocolHandler`, strict per-action validation, deterministic fixture exporter) and commit golden fixtures in `Tests/fixtures/protocol/plugins/*.json`.
   - Mirror 1:1 in Rust: `shell-rs/src/plugins_protocol.rs`, `shell-rs/src/lib.rs`, `shell-rs/src/protocol.rs`, `shell-rs/src/transport.rs` (highest-revision coalescing + `request_plugins_snapshot` / `send_plugins_command`), `shell-rs/tests/plugins_protocol_fixtures.rs`, and loopback test in `shell-rs/tests/transport_loopback.rs`.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-250 and ADR-385 Rule 5 Steps 1–2 for the Plugins destination following the established Logs, Home (`TASK-51255`), and ACP (`TASK-51260`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `tldw_chatbook/Plugins/plugins_view_service.py` is strictly app-free and Textual-free, owns `PluginsViewService` plus pure browse/details/status/action helpers, and refuses stale workspace results across async operations.
- [x] `tldw_chatbook/UI/Screens/plugins_screen.py` delegates pure derivations to `Plugins/plugins_view_service.py` without breaking lazy service creation, `Tests/UI/test_plugins_browse.py`, `Tests/UI/test_plugins_navigation.py`, or `Tests/Architecture/test_timer_path_static_update_inventory.py`.
- [x] `tldw_chatbook/Canvas/control_protocol.py` and `tldw_chatbook/Plugins/protocol.py` implement strict v3 `plugins.*` envelopes + coalescable `plugins.changed` with deterministic fixtures under `Tests/fixtures/protocol/plugins/`.
- [x] `shell-rs/src/plugins_protocol.rs`, `protocol.rs`, and `transport.rs` mirror Python validation 1:1, decode all committed fixtures, and pass Rust loopback coalescing tests.
- [x] Python tests (`Tests/Plugins/test_plugins_view_service_and_protocol.py`, `Tests/UI/test_plugins_*.py`, `Tests/Canvas/test_control_protocol.py`, `Tests/Architecture/test_layer_direction.py`, `Tests/Architecture/test_timer_path_static_update_inventory.py`), Rust (`fmt`/`clippy`/`test`), `ruff`, `./scripts/preflight.sh`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes
- Completed R1 → R2 `/requesting-code-review` with **Gemini 4 Neon** (`Ready to merge? Yes`, 0 Critical / 0 Important / 0 Minor remaining).
- Verified with `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --test plugins_protocol_fixtures --locked` (4/4), `cargo test --test transport_loopback --locked` (7/7), `ruff check`, targeted `pytest` (`test_plugins_view_service_and_protocol.py` + `test_control_protocol.py`: 91 passed; plus full `test_plugins_browse.py`, `test_plugins_navigation.py`, `test_layer_direction.py`), `Tests/lint/mypy_gate.py` (`MYPY RATCHET OK`), and `./scripts/preflight.sh`.
