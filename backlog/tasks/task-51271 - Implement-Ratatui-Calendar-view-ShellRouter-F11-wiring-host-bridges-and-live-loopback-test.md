---
id: task-51271
title: Implement Ratatui Calendar view, ShellRouter F11 wiring, host bridges, and live loopback test
status: In Progress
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
- [ ] `shell-rs/src/calendar_view.rs` implements a pure Ratatui `CalendarView` covering all 6 Calendar views (`agenda`, `week`, `sync`, `month`, `day`, `free_busy`), view-gated CRUD/occurrence-exception/sync modals & actions, `Ctrl`/`Alt` modal guards, item-bound modal reconciliation, `PageUp`/`PageDown` scrolling, ANSI/OSC/C1 sanitization, revision monotonicity, and ADR-299 footer hints.
- [ ] `ShellRouter` (`shell-rs/src/shell_router.rs`) and `shell-rs/src/main.rs` wire `NativeDestination::Calendar` (`F11`), Home deep-link handoff, `open_linked` navigation routing, `--demo-calendar`, `--demo-shell`/`--live-shell --start calendar`, and `CHATBOOK_SHELL_FLIPPED_ROUTES` support.
- [ ] Python host bridges (`Logs/shell_host_bridge.py`, `Chat/console_shell_host.py`, `Web_Server/external_shell_host.py`) wire `calendar_handler`, highest-revision `publish_calendar_changed`, `"calendar"` route-guard flip/rollback, lazy demo & app service resolution (zero eager DB open), and subscription cleanup.
- [ ] Rust view/router tests, Python bridge tests, live Python↔Rust loopback test, `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

Pending implementation.
