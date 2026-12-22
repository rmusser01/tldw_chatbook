---
id: TASK-47976
title: 'Calendar: screen lazy-split docstring, AST timer guard, and cross-source in-flight polish'
status: Done
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-22 12:05'
labels:
  - calendar
  - ui
  - tech-debt
dependencies: []
priority: low
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - tldw_chatbook/UI/Calendar/calendar_screen.py
  - tldw_chatbook/UI/Calendar/calendar_screen_ops.py
  - tldw_chatbook/UI/Calendar/calendar_screen_sync_ops.py
  - Tests/UI/test_calendar_screen.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The final local code review on PR #4193 (`f4a7f550b2`) approved the lazy split of `CalendarScreen` with three minor non-blocking polish notes: keeping the shell docstring in sync with all four lazily-imported sibling modules, widening the AST `set_interval` regression test to scan all four split modules, and tightening cross-source/unmount guards for in-flight server mutation errors, reselection callbacks, and CalDAV delete confirmations.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `tldw_chatbook/UI/Calendar/calendar_screen.py` module docstring accurately lists all four lazily-imported sibling modules including `calendar_screen_sync_ops`.
- [x] #2 `test_calendar_screen_adr299_bindings_safe_and_no_repeating_timers` in `Tests/UI/test_calendar_screen.py` AST-scans `calendar_screen.py` and all four split sibling modules (`calendar_screen_view.py`, `calendar_screen_ops.py`, `calendar_screen_runtime.py`, `calendar_screen_sync_ops.py`) for repeating timers.
- [x] #3 In-flight server `CalendarRouteDisabledError` handling, `_create_op`/`_copy_op` reselection state, and CalDAV account/binding delete confirmation callbacks guard against unmounted screens and mid-flight `server` to `local` source switches, with unit tests covering each race.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
- Updated `tldw_chatbook/UI/Calendar/calendar_screen.py` module docstring to list all four lazily-imported sibling modules (`calendar_screen_view`, `calendar_screen_runtime`, `calendar_screen_ops`, `calendar_screen_sync_ops`).
- Widened `test_calendar_screen_adr299_bindings_safe_and_no_repeating_timers` to assert all four sibling modules are documented in the module docstring and to AST-scan `calendar_screen.py` plus all split sibling modules (and `calendar_extended_views.py` when present) for repeating `set_interval` calls.
- Hardened `run_mutation_worker`, `handle_operation_error`, `_create_op`/`_copy_op` reselection, modal dismiss callbacks, and CalDAV account/binding delete confirmation callbacks (`expected_mode` + `is_screen_active` checking `is_mounted`, `is_running`, and source mode) in `calendar_screen_ops.py` and `calendar_screen_sync_ops.py`, with regression tests in `Tests/UI/test_calendar_screen.py`.
<!-- SECTION:NOTES:END -->
