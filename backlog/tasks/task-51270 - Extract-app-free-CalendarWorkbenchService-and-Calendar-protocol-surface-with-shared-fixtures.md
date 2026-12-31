---
id: task-51270
title: Extract app-free CalendarWorkbenchService and Calendar protocol surface with shared fixtures
status: Done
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
- [x] `tldw_chatbook/Calendar_Interop/calendar_workbench_service.py` provides an app-free, Textual-free, `UI`-import-free `CalendarWorkbenchService` over `CalendarScopeService` supporting all 6 Calendar views (`agenda`, `week`, `sync`, `month`, `day`, `free_busy`), filtering, day bucketing/free-busy computation, item/calendar/annotation/tag/link/reminder/occurrence-exception/sync commands, safe internal link handoff, capability gating, and monotonic revisions.
- [x] Strict v3 `calendar.*` messages (`calendar.snapshot.*`, `calendar.command.*`, `calendar.changed`) are registered in `Canvas/control_protocol.py`, implemented in `Calendar_Interop/protocol.py` with host-side capping/sanitization, and mirrored 1:1 in `shell-rs/src/calendar_protocol.rs` and `shell-rs/src/transport.rs` with 6 golden fixtures under `Tests/fixtures/protocol/calendar/`.
- [x] Python tests (`Tests/Calendar/test_calendar_workbench_service_and_protocol.py`), Rust fixture/loopback tests (`shell-rs/tests/calendar_protocol_fixtures.rs`, `shell-rs/tests/transport_loopback.rs`), `ruff`, `mypy`, `check_persistent_diagnostic_inventory.py --diff`, `test_layer_direction.py`, `test_module_size_ratchet.py`, `cargo fmt/clippy/test`, and **Gemini 4 Neon** `/requesting-code-review` all pass.
<!-- AC:END -->

## Implementation Notes

- **Step 1 (`tldw_chatbook/Calendar_Interop/calendar_workbench_service.py`)**: App-free, Textual-free, `UI`-import-free `CalendarWorkbenchService` over `CalendarScopeService` supporting all 6 views (`agenda`, `week`, `sync`, `month`, `day`, `free_busy`), ADR-431 DST-aware day bucketing & 25-hour fall-back days, atomic `set_filter`, full CRUD + local recurrence occurrence exceptions (`series`/`single`/`following` edit, `series`/`single` delete), annotations, tags, allowlisted internal link creation & safe deep-link navigation (`scheduled_task`, `note`, `media`, `conversation`) rejecting C0/DEL/C1 controls & external schemes, reminders, credential-free CalDAV sync actions, path/URL-userinfo/auth-token error redaction, serialized `_mutation_lock`, monotonic revisions, exception-isolated `subscribe`, and closed-state enforcement in `aclose()`.
- **Step 2 (`tldw_chatbook/Canvas/control_protocol.py`, `tldw_chatbook/Calendar_Interop/protocol.py`, `shell-rs/src/calendar_protocol.rs`, `shell-rs/src/protocol.rs`, `shell-rs/src/lib.rs`, `shell-rs/src/transport.rs`)**: Strict v3 `calendar.snapshot.request`/`.response`, `calendar.command.request`/`.response`, and content-free `calendar.changed` with 1:1 Python↔Rust validation (strict explicit-`null` rejection, ASCII-digit ISO date validation, lone-surrogate safety, cross-field snapshot invariants, `MAX_CALENDAR_DAY_MINUTES = 1560`), 6 golden fixtures under `Tests/fixtures/protocol/calendar/` (including 28 cross-language negative fixture cases), and highest-revision `calendar.changed` coalescing on `ShellControlSession`.
- **Verification**:
  - `ruff check`: 0 issues; `mypy`: 0 issues; `scripts/check_persistent_diagnostic_inventory.py --diff`: no drift.
  - `pytest -q Tests/Calendar/test_calendar_workbench_service_and_protocol.py Tests/Architecture/test_layer_direction.py Tests/Architecture/test_module_size_ratchet.py`: 240 passed (9/9 Calendar + 231/231 Architecture).
  - `cargo fmt --check`, `cargo clippy --all-targets --locked -- -D warnings`, `cargo test --locked`: all 22 Rust test binaries passed (including 28 invalid calendar fixtures and 11/11 transport loopback tests).
- **Code Review**: Gemini 4 Neon `/requesting-code-review` R1 flagged 3 Critical + 6 Important + 5 Minor findings; all addressed in `4a60dc4a06` and verified in **Gemini 4 Neon R2 (`Ready to merge? Yes`, 0 Critical, 0 Important)**.
