---
id: TASK-47974
title: 'Calendar: Month, Day, and Free-busy views plus occurrence exception editor'
status: To Do
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-20 11:55'
labels:
  - calendar
  - ui
dependencies: []
priority: low
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - Docs/superpowers/specs/2026-12-08-calendar-feature-design.md
  - tldw_chatbook/UI/Calendar/calendar_screen.py
  - tldw_chatbook/Calendar_Interop/recurrence.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Both `tldw_server#3019` and Chatbook Calendar v1 shipped Agenda and Week views and locked recurring occurrence edits to series-level fields. Adding Month, Day, and Free-busy views plus per-occurrence recurrence exception editing (single occurrence vs. this-and-following vs. entire series) expands temporal planning once server and local schemas support occurrence overrides.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The F11 Calendar screen supports keyboard-navigable Month, Day, and Free-busy views alongside Agenda and Week using `$ds-*` design tokens and ADR-299 keybinding conventions.
- [ ] #2 Recurring series support editing or cancelling a single occurrence (`EXDATE` / override record) as well as editing the entire series in `local` mode and in `server` mode when the server contract advertises support.
- [ ] #3 Where a connected server lacks occurrence-override or free-busy endpoints, the UI degrades honestly via capability gating without crashing or losing user edits.
- [ ] #4 Automated recurrence, storage, and TUI tests cover Month/Day/Free-busy navigation, occurrence overrides, DST boundaries, and narrow-terminal layouts.
<!-- AC:END -->
