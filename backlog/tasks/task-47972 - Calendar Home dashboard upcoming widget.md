---
id: TASK-47972
title: 'Calendar: Home dashboard upcoming widget'
status: To Do
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-20 11:55'
labels:
  - calendar
  - ui
  - home
dependencies: []
priority: medium
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - Docs/superpowers/specs/2026-12-08-calendar-feature-design.md
  - tldw_chatbook/Calendar_Interop/calendar_scope_service.py
  - backlog/docs/design-language.md
  - backlog/docs/component-patterns.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4193 added the F11 Calendar destination while deferring Home screen integration. Surfacing an upcoming Calendar summary widget on the Home dashboard gives users immediate visibility into today's and upcoming events/todos with one-key navigation into the F11 Calendar screen, without creating a feature DB file on cold boot or slowing app startup.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The Home screen displays an upcoming Calendar items widget summarizing near-term events, dated todos, and linked projections for the active Calendar source mode, with a truthful empty state when no items or DB exist yet.
- [ ] #2 Loading the Home screen on a fresh profile never creates `tldw_chatbook_calendar.db` on disk and stays within all ADR-097 startup and screen pre-import payload budgets.
- [ ] #3 Selecting an item or activating the widget navigates cleanly to the F11 Calendar destination (optionally focusing the selected item) with `markup=False` safety on user titles and strict `$ds-*` design-token compliance.
- [ ] #4 Automated UI and startup-budget tests cover populated, empty, unavailable-server, and cold-boot states without repeating timers.
<!-- AC:END -->
