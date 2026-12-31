---
id: task-51271
title: Implement Ratatui Calendar view, ShellRouter F11 wiring, host bridges, and live loopback test
status: Done
assignee:
  - '@agent'
created_date: '2026-12-30 21:16'
labels:
  - architecture
  - ratatui
  - calendar
  - adr-385
  - adr-250
dependencies:
  - task-51270
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 3 & 4** for the **Calendar (`F11`)** destination, stacked on `#4687` (`arch/calendar-service-and-protocol`):

1. **Step 3 — Pure Ratatui `CalendarView` (`shell-rs/src/calendar_view.rs`)**:
   - Render all 6 ADR-386/ADR-431 Calendar views (`1` Agenda, `2` Week, `3` Sync, `4` Month, `5` Day, `6` Free-busy) with adaptive `Split`/`Stacked`/`ListOnly` layouts, day buckets / month grid / free-busy bar & free-slot rendering, inspector detail pane (annotations, tags, internal links), filter status bar, and ADR-299 view/loading footer hints.
   - Support full keyboard navigation (`j`/`k`, `h`/`l`, `[`/`]`, `g`, `Enter` strictly in Month view to drill into Day, `/`, `x`, `i`, `r`, `s`, `Tab`/`F6`, `PageUp`/`PageDown`), strict view-gating between temporal CRUD modals (`n`, `c`, `e`, `d`, `y`, `a`, `t`, `u`, `m`, `o`) and Sync actions (`v`, `w`, `z`, `e`, `a`, `x`), `Ctrl`/`Alt` modifier guards across every modal & filter prompt, item-bound modal reconciliation, revision monotonicity, and ANSI/OSC/C1 sanitization.
2. **Step 4 — Unified `ShellRouter` (`F11`), CLI flags, Python host bridges, and live loopback test**:
   - Wire `NativeDestination::Calendar` (`F11`), `calendar_available`, Home Upcoming Calendar deep-link handoff (`view_mode`, `anchor_date`, `source_mode`, `item_id`, `calendar_item_id`), Calendar `open_linked` routing (`schedules` natively in `ShellRouter`, `library` via Textual handoff), `hydrate_calendar` + `probe_optional_calendar`, `--demo-calendar`, `--demo-shell`/`--live-shell --start calendar`, and `CHATBOOK_SHELL_FLIPPED_ROUTES` support.
   - Wire Python host bridges in `Logs/shell_host_bridge.py`, `Chat/console_shell_host.py`, and `Web_Server/external_shell_host.py` with `calendar_handler`, highest-revision `publish_calendar_changed`, `"calendar"` route-guard flip/rollback, lazy `_build_demo_calendar_service` (with partial-failure `aclose()` teardown) + `--emit-calendar-after-ms`, lazy `_resolve_app_calendar_service` (zero eager SQLite open), and `AppConsoleShellBridge` subscription cleanup.
   - Verify with Rust view/router tests (`shell-rs/tests/calendar_view_and_router.rs`), Python bridge tests (`Tests/Calendar/test_calendar_shell_host_bridge.py`), and a live Python↔Rust loopback test (`real_python_host_and_rust_shell_router_drive_live_calendar`).

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 3–4 for the Calendar destination following the established Home, ACP, Plugins, Kanban (`TASK-51265`), Schedules (`TASK-51267`), and Workflows (`TASK-51269`) pattern.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] `shell-rs/src/calendar_view.rs` implements a pure Ratatui `CalendarView` covering all 6 Calendar views (`agenda`, `week`, `sync`, `month`, `day`, `free_busy`), view-gated CRUD/occurrence-exception/sync modals & actions, `Ctrl`/`Alt` modal guards, item-bound modal reconciliation, `PageUp`/`PageDown` scrolling, ANSI/OSC/C1 sanitization, revision monotonicity, and ADR-299 footer hints.
- [x] `ShellRouter` (`shell-rs/src/shell_router.rs`) and `shell-rs/src/main.rs` wire `NativeDestination::Calendar` (`F11`), Home deep-link handoff, `open_linked` navigation routing, `--demo-calendar`, `--demo-shell`/`--live-shell --start calendar`, and `CHATBOOK_SHELL_FLIPPED_ROUTES` support.
- [x] Python host bridges (`Logs/shell_host_bridge.py`, `Chat/console_shell_host.py`, `Web_Server/external_shell_host.py`) wire `calendar_handler`, highest-revision `publish_calendar_changed`, `"calendar"` route-guard flip/rollback, lazy demo & app service resolution (zero eager DB open), and subscription cleanup.
- [x] Rust view/router tests, Python bridge tests, live Python↔Rust loopback test, `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- Commits on `arch/calendar-ratatui-view` (base `480068fee7`, PR #4687):
  - `19d0144f6e`: Pure Ratatui `CalendarView` (`shell-rs/src/calendar_view.rs`), `CalendarCommandRequest::validate()` (`shell-rs/src/calendar_protocol.rs`), `ShellRouter` (`F11`) & CLI wiring (`shell-rs/src/shell_router.rs`, `shell-rs/src/main.rs`, `shell-rs/src/lib.rs`), Python host bridges (`Calendar_Interop/protocol.py`, `Logs/shell_host_bridge.py`, `Chat/console_shell_host.py`, `Web_Server/external_shell_host.py`), and Rust/Python/live-loopback test suites.
  - `d66ee5dbcd`: Addressed all 14 Gemini 4 Neon Round 1 findings (3 Critical, 7 Important, 4 Minor), including UTF-8 char-boundary clipping & submit-time protocol bounds (`CreateReminder` <= 200B, `EditItem` <= 500B, `EditTags` <= 128B per tag), ADR-299 modal/loading footer hints, modal cancellation on destination switch, `c` (`NewCalendar`) sync/`route_disabled` gating & full modal reconciliation, `e`/`d` notices for non-editable items, `b` (`select_binding`) cycling in Sync view, wrapped inspector scroll clamping, uniform `error_message` banner rendering across all 6 views, and expanded regression tests.
- Verification:
  - `ruff check` + `mypy` on all touched Python files: 0 issues.
  - `scripts/check_persistent_diagnostic_inventory.py --diff`: no drift.
  - `cargo fmt --check` + `cargo clippy --all-targets --locked -- -D warnings`: 0 warnings.
  - Targeted pytest (`Tests/Calendar/test_calendar_workbench_service_and_protocol.py`, `Tests/Calendar/test_calendar_shell_host_bridge.py`, `Tests/Architecture/test_layer_direction.py`, `Tests/Architecture/test_module_size_ratchet.py`): all passing.
  - Full Rust test & live loopback suite (`CHATBOOK_LOOPBACK_PYTHON=... cargo test --locked`): 23/23 test binaries passed including `real_python_host_and_rust_shell_router_drive_live_calendar`.
  - Gemini 4 Neon `/requesting-code-review`: Round 2 `Ready to merge? Yes`.
