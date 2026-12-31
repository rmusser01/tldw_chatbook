---
id: task-51270
title: Extract app-free CalendarWorkbenchService and Calendar protocol surface with shared fixtures
status: In Progress
assignee:
  - '@agent'
created_date: '2026-12-30 15:42'
labels:
  - architecture
  - ratatui
  - calendar
  - adr-385
  - adr-250
dependencies:
  - task-51269
priority: high
---

## Description

Implement **ADR-385 Rule 5 Steps 1 & 2** and **ADR-250** for the **Calendar (`F11`)** destination, stacked on `#4680` (`arch/workflows-ratatui-view`):

1. **Step 1 — App-free `CalendarWorkbenchService` (`tldw_chatbook/Calendar_Interop/calendar_workbench_service.py`)**:
   - Build an app-free, Textual-free, `UI`-import-free `CalendarWorkbenchService` over `CalendarScopeService` supporting all 6 Calendar views (`agenda`, `week`, `sync`, `month`, `day`, `free_busy`), DST-aware window stepping & day bucketing (month grid, day schedule with free gaps, 7-day 08:00–20:00 free-busy summaries), source/calendar/kind/text filtering, item selection & inspector annotations/links, full item CRUD & local recurrence occurrence exceptions (`series`/`single`/`following` edits and `series`/`single` deletion per ADR-431), copy-to-local, annotations, local tags, internal links & safe allowlisted deep-link navigation (`scheduled_task`, `note`, `media`, `conversation`), reminders, CalDAV sync inspection & actions (accounts/bindings/events/verify/discover/revoke/delete/sync/enable/disable/bind/auto-sync toggle), source switching (`local`/`server`), serialized `_mutation_lock`, monotonic `revision`, and exception-isolated `subscribe(listener)` push notifications.
2. **Step 2 — Strict v3 `calendar.*` protocol, golden fixtures, and Rust mirror**:
   - Register `calendar.snapshot.request`/`.response`, `calendar.command.request`/`.response`, and content-free `calendar.changed` in `tldw_chatbook/Canvas/control_protocol.py`.
   - Implement `tldw_chatbook/Calendar_Interop/protocol.py` (`CalendarProtocolHostHandler`, strict validation, char/byte-bounded sanitization & wire capping, cross-field invariants, path-free error messages).
   - Commit 6 golden fixtures under `Tests/fixtures/protocol/calendar/` (including cross-language negative fixture cases) and a 1:1 Rust mirror (`shell-rs/src/calendar_protocol.rs`, `protocol.rs`, `transport.rs`, `lib.rs`) with highest-revision `calendar.changed` coalescing and cross-language fixture + loopback tests.

ADR required: no
ADR path: N/A
Reason: Direct implementation of ADR-385 Rule 5 Steps 1–2 and ADR-250 for the Calendar destination following the established Home, ACP, Plugins, Kanban (`TASK-51264`), Schedules (`TASK-51266`), and Workflows (`TASK-51268`) pattern and preserving ADR-386 / ADR-415 / ADR-431 Calendar contracts.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] `tldw_chatbook/Calendar_Interop/calendar_workbench_service.py` provides an app-free, Textual-free, `UI`-import-free `CalendarWorkbenchService` over `CalendarScopeService` supporting all 6 Calendar views (`agenda`, `week`, `sync`, `month`, `day`, `free_busy`), filtering, day bucketing/free-busy computation, item/calendar/annotation/tag/link/reminder/occurrence-exception/sync commands, safe internal link handoff, capability gating, and monotonic revisions.
- [ ] Strict v3 `calendar.*` messages (`calendar.snapshot.*`, `calendar.command.*`, `calendar.changed`) are registered in `Canvas/control_protocol.py`, implemented in `Calendar_Interop/protocol.py` with host-side capping/sanitization, and mirrored 1:1 in `shell-rs/src/calendar_protocol.rs` and `shell-rs/src/transport.rs` with 6 golden fixtures under `Tests/fixtures/protocol/calendar/`.
- [ ] Python tests (`Tests/Calendar/test_calendar_workbench_service_and_protocol.py`), Rust fixture/loopback tests (`shell-rs/tests/calendar_protocol_fixtures.rs`, `shell-rs/tests/transport_loopback.rs`), `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

Pending implementation.
