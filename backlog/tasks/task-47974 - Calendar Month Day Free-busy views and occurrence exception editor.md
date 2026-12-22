---
id: TASK-47974
title: 'Calendar: Month, Day, and Free-busy views plus occurrence exception editor'
status: Done
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-22 18:45'
labels:
  - calendar
  - ui
dependencies: []
priority: low
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - backlog/decisions/418-calendar-extended-views-and-occurrence-exceptions.md
  - Docs/superpowers/specs/2026-12-08-calendar-feature-design.md
  - Docs/superpowers/specs/2026-12-22-calendar-extended-views-design.md
  - Docs/superpowers/plans/2026-12-22-calendar-extended-views.md
  - tldw_chatbook/UI/Calendar/calendar_screen.py
  - tldw_chatbook/UI/Calendar/calendar_extended_views.py
  - tldw_chatbook/Calendar_Interop/recurrence.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both `tldw_server#3019` and Chatbook Calendar v1 shipped Agenda and Week views and locked recurring occurrence edits to series-level fields. Adding Month, Day, and Free-busy views plus per-occurrence recurrence exception editing (single occurrence vs. this-and-following vs. entire series) expands temporal planning once server and local schemas support occurrence overrides.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The F11 Calendar screen supports keyboard-navigable Month, Day, and Free-busy views alongside Agenda and Week using `$ds-*` design tokens and ADR-299 keybinding conventions.
- [x] #2 Recurring series support editing or cancelling a single occurrence (`EXDATE` / override record) as well as editing the entire series in `local` mode and in `server` mode when the server contract advertises support.
- [x] #3 Where a connected server lacks occurrence-override or free-busy endpoints, the UI degrades honestly via capability gating without crashing or losing user edits.
- [x] #4 Automated recurrence, storage, and TUI tests cover Month/Day/Free-busy navigation, occurrence overrides, DST boundaries, and narrow-terminal layouts.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented per ADR-418 (`backlog/decisions/418-calendar-extended-views-and-occurrence-exceptions.md`), design spec (`Docs/superpowers/specs/2026-12-22-calendar-extended-views-design.md`), and implementation plan (`Docs/superpowers/plans/2026-12-22-calendar-extended-views.md`):

- **Recurrence & Local Storage (`Calendar_Interop/`):** Added `LocalRecurrenceRule.to_rrule()`, `count_rule_occurrences_before()`, `split_rrule_at()`, and `partition_temporal_list()` in `recurrence.py`; atomic `create_item_in_tx()` and `touch_item_updated_at_in_tx()` in `local_calendar_db.py` (preserving `SCHEMA_VERSION == 2`); transactional `cancel_occurrence()`, `edit_occurrence_single()`, and `edit_occurrence_following()` in `local_calendar_service.py`; and `supports_occurrence_exceptions()`, `occurrence_exception_capability()`, and scope exception routing in `calendar_scope_service.py` (without altering `get_capabilities(mode="server")`).
- **View Models & Modals (`UI/Calendar/`):** Added multi-day and DST-safe `month_grid_bounds()`, `shift_month()`, `build_month_grid()`, `build_day_schedule()`, and `build_free_busy_week()` in `calendar_models.py` (zero Textual imports); added `CalendarOccurrenceScopeModal` and `CalendarItemModal(..., edit_scope=..., capability_notice=...)` in `calendar_modals.py`.
- **Lazy Views, Screen Wiring & CSS (`UI/Calendar/`, `css/features/_calendar.tcss`):** Added lazily-imported `calendar_extended_views.py` (`CalendarMonthView`, `CalendarDayView`, `CalendarFreeBusyView`, zero `set_interval`, `markup=False` on user text); wired views `4`/`5`/`6`, Month-only `Enter` drill-down, two-row `80x24`-safe header, and local/server recurring occurrence edit & delete flows across `calendar_screen*.py` with zero new top-level imports in `calendar_screen.py`; rebuilt `screen_feature_calendar.tcss` using `$ds-*` tokens exclusively.
<!-- SECTION:NOTES:END -->
