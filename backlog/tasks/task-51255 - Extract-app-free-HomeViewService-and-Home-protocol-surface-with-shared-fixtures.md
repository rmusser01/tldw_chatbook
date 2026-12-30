---
id: TASK-51255
title: Extract app-free HomeViewService and Home protocol surface with shared fixtures (ADR-250 / ADR-385 Steps 1 & 2)
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-29 18:55'
updated_date: '2026-12-29 18:55'
labels:
  - architecture
  - ratatui
  - home
  - adr-250
  - shell-rs
dependencies:
  - TASK-51254
priority: high
references:
  - backlog/decisions/250-application-services-bundle.md
  - backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md
  - tldw_chatbook/Home/home_view_service.py
  - tldw_chatbook/Home/protocol.py
  - tldw_chatbook/UI/Screens/home_screen.py
  - tldw_chatbook/Canvas/control_protocol.py
  - shell-rs/src/protocol.rs
  - shell-rs/src/home_protocol.rs
  - Tests/fixtures/protocol/home/home_snapshot_response.json
  - Tests/fixtures/protocol/home/home_command_request.json
  - Tests/fixtures/protocol/home/home_command_response.json
  - Tests/fixtures/protocol/home/home_changed.json
  - Tests/Home/test_home_view_service_and_protocol.py
  - shell-rs/tests/home_protocol_fixtures.rs
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Implements ADR-385 Rule 5 Steps 1 & 2 and ADR-250 extraction for the `Home` (`Ctrl+1`) destination — the third Ratatui migration target after `Logs` and `Console`: extracts an app-free, Textual-free `HomeViewService` (`tldw_chatbook/Home/home_view_service.py`) owning triage snapshot projection, row selection, rail section preferences, primary-action context, content-item deep-link resolution, and control dispatch; defines the strictly validated v3 `home.*` wire protocol (`tldw_chatbook/Home/protocol.py`, `Canvas/control_protocol.py`, `shell-rs/src/home_protocol.rs`) with shared JSON fixtures (`Tests/fixtures/protocol/home/*.json`); and delegates `HomeScreen`'s pure helper/routing logic to `HomeViewService` without regressing any existing Home UI behavior.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `tldw_chatbook/Home/home_view_service.py` provides an app-free, Textual-free `HomeViewService` (zero `textual` imports, zero `App` reference) owning Home triage snapshots, row selection, rail preferences, primary-action navigation context, content-item deep-link resolution, and control dispatch
- [x] #2 `tldw_chatbook/Home/protocol.py`, `Canvas/control_protocol.py`, `shell-rs/src/protocol.rs`, `shell-rs/src/home_protocol.rs`, and `Tests/fixtures/protocol/home/*.json` define and validate `home.snapshot.request/response`, `home.command.request/response`, and coalescable `home.changed` with byte-for-byte Python/Rust parity
- [x] #3 `tldw_chatbook/UI/Screens/home_screen.py` delegates pure content-record merging, primary-action context, and content-item navigation resolution to `HomeViewService` helpers while keeping all existing `Tests/Home/` and `Tests/UI/test_home_*.py` suites passing
- [x] #4 Rust (`cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`), Python targeted tests + `ruff`, `./scripts/preflight.sh`, and Carbon review pass
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
```text
ADR required: no
ADR path: backlog/decisions/385-ratatui-terminal-client-host-process-and-terminal-handoff.md, backlog/decisions/250-application-services-bundle.md (existing ADRs)
Reason: Direct implementation of ADR-385 Rule 5 Steps 1 & 2 and ADR-250 for the Home destination, mirroring Logs (`LogsViewService` + `LogsProtocolHandler`).
```

1. Create `tldw_chatbook/Home/home_view_service.py` (app-free, zero Textual imports) moving pure content-record, primary-action context, and content-item navigation helpers out of `home_screen.py` and wrapping `build_home_triage_state` / `summarize_home_dashboard` / `HomeRailPreferences` behind `HomeViewService`.
2. Create `tldw_chatbook/Home/protocol.py` (`HomeProtocolHandler`, `HOME_PROTOCOL_SCHEMA_VERSION = 1`, `HomeSnapshotResponse`, `HomeCommandRequest`, `HomeCommandResponse`, `HomeChangedEvent`) and register `home.*` messages cleanly in `Canvas/control_protocol.py` (with `home.changed` in `_COALESCABLE_EVENT_TYPES`).
3. Add Rust typed models in `shell-rs/src/home_protocol.rs` (wired into `lib.rs`, `protocol.rs`, and `transport.rs`), plus shared JSON fixtures in `Tests/fixtures/protocol/home/`.
4. Delegate `UI/Screens/home_screen.py`'s pure helpers to `tldw_chatbook.Home.home_view_service` with zero behavior regressions.
5. Add comprehensive Python (`Tests/Home/test_home_view_service_and_protocol.py`) and Rust (`shell-rs/tests/home_protocol_fixtures.rs`) tests, run full verification + `./scripts/preflight.sh`, complete Carbon review, and open stacked PR targeting `#4634`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Extracted `HomeViewService` + pure Home helpers (`home_runtime_status_label`, `home_primary_action_context`, `home_response_total`, `home_record_timestamp`, `home_content_records`, `home_content_resume_fields`, `resolve_home_content_item_navigation`, `HOME_CONTROL_METHODS`, `HOME_CONTROL_METHODS_WITH_TARGET_ROUTE`) into `tldw_chatbook/Home/home_view_service.py`.
- Removed the upward import `tldw_chatbook.Home.dashboard_state -> tldw_chatbook.UI.Navigation.shell_destinations` (deleting its row from `Tests/Architecture/layer_direction_allowlist.tsv`) and replaced it with a pure Textual-free route label map pinned by `test_home_route_label_matches_shell_destinations`, so importing `Home.home_view_service` and `Home.protocol` loads zero `textual.*` modules (verified in a fresh subprocess).
- Added strict v3 `home.*` protocol handler (`tldw_chatbook/Home/protocol.py`), broker/client wiring (`tldw_chatbook/Canvas/control_protocol.py` including `send_home_changed_event` and `_COALESCABLE_EVENT_TYPES`), Rust typed models (`shell-rs/src/home_protocol.rs`, `lib.rs`, `protocol.rs`, `transport.rs`), and 4 shared fixtures under `Tests/fixtures/protocol/home/`.
- Delegated `tldw_chatbook/UI/Screens/home_screen.py` pure helpers to `tldw_chatbook.Home.home_view_service`.
- Verification: Rust `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `home_protocol_fixtures` (4/4); Python `Tests/Home/`, `Tests/Canvas/test_control_protocol.py`, `Tests/Architecture/test_module_size_ratchet.py`, `Tests/Architecture/test_shell_contract.py` (459 passed), plus `Tests/UI/test_home_*.py` + `Tests/UI/test_library_read_later_findable.py` (401 passed); `./scripts/preflight.sh` green.
- Carbon Round 1 findings (7 Important, 8 Minor) resolved in `98e61dcd7c`; Carbon Round 2 approved (`Ready to merge? Yes`, 0 Critical, 0 Important). Post-fix Rust (4/4), Python (457 passed), and `./scripts/preflight.sh` all green.
<!-- SECTION:NOTES:END -->
