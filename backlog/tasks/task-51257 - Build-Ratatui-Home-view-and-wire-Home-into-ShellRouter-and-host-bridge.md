---
id: task-51257
title: Build Ratatui Home view and wire Home into ShellRouter and host bridge
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-29 21:00'
labels:
  - architecture
  - ratatui
  - home
  - adr-385
dependencies:
  - task-51255
priority: high
---

## Description

Complete ADR-385 Rule 5 Step 3 for the Home destination on top of `TASK-51255` (`HomeViewService` + v3 `home.*` protocol): implement the pure Ratatui `home_view` triage rail + focus canvas, wire `home.*` RPCs and coalesced `home.changed` pushes into `ShellControlSession`, integrate `NativeDestination::Home` (`Ctrl+1`) into `ShellAppState` (`shell_router.rs`) and `tldw-shell` (`main.rs`), and expose `home.*` on the Python host bridges (`LogsShellHostBridge`, `console_shell_host.py`, and `Web_Server/external_shell_host.py`) with zero upward layer-direction imports.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Step 3 and ADR-250 using the v3 `home.*` protocol established in `TASK-51255`.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/home_view.rs` implements `HomeViewState`, `HomeUiIntent`, keyboard handling (`Tab`/`Left`/`Right`, `j`/`k`/arrows, `1`-`4` rail section toggles, `Enter`, `p`, `r`, global shortcuts), ANSI/control escape sanitization via `sanitize_display_line`, `$ds-*` `ResolvedPalette` styling, and honest ADR-299 footer hints.
- [x] `shell-rs/src/transport.rs` coalesces `home.changed` push events latest-wins by revision and provides `take_home_changed`, `wait_home_changed`, `request_home_snapshot`, and `send_home_command`.
- [x] `shell-rs/src/shell_router.rs` registers `NativeDestination::Home` (`"home"`, `Ctrl+1`), handles `HomeSnapshot`/`HomeCommand`, routes `HomeNavigationPayload` targets natively (`chat` -> Console, `logs` -> Logs) or via `UnmigratedDestination` handoff, includes Home pending approvals in `global_attention_badge`, and marks Home stale on handoff return.
- [x] `shell-rs/src/main.rs` supports `--demo-home`, `--demo-shell --start home`, and `--live-shell --start home` with `CHATBOOK_SHELL_FLIPPED_ROUTES` gated on Home start/service availability and full live reconcile/navigation loop.
- [x] Python host bridges (`LogsShellHostBridge`, `Chat/console_shell_host.py`, `Web_Server/external_shell_host.py`) wire `home.*` dispatch, coalesced `publish_home_changed`, `"home"` route-guard ownership/rollback, and demo Home host hooks with zero upward layer-direction imports.
- [x] Unit, TestBackend render, Python bridge, and real Rust<->Python loopback tests pass along with `cargo fmt --check`, `cargo clippy -D warnings`, `ruff`, architecture tests, `./scripts/preflight.sh`, and Carbon review.
<!-- AC:END -->
