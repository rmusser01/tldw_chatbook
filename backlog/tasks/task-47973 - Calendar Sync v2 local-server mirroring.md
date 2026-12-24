---
id: TASK-47973
title: 'Calendar: Sync v2 local-server mirroring'
status: Done
assignee: []
created_date: '2026-12-20 11:55'
updated_date: '2026-12-21 14:15'
labels:
  - calendar
  - sync
  - interop
dependencies: []
priority: medium
references:
  - backlog/decisions/386-calendar-local-server-interop-and-screen.md
  - backlog/decisions/417-calendar-local-server-sync-mirroring.md
  - Docs/superpowers/specs/2026-12-08-calendar-feature-design.md
  - Docs/superpowers/specs/2026-12-21-calendar-sync-mirror-design.md
  - Docs/superpowers/plans/2026-12-21-calendar-sync-mirror.md
  - tldw_chatbook/Calendar_Interop/calendar_scope_service.py
  - tldw_chatbook/Calendar_Interop/local_calendar_db.py
  - tldw_chatbook/Calendar_Interop/calendar_mirror_service.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Calendar v1 treats `local` and `server` backends as separate source modes (`SEPARATED_SOURCES`), leaving users who work offline on local calendars without a way to mirror changes to and from a companion `tldw_server`. Adding Sync v2 mirroring provides explicit, conflict-safe synchronization between `calendar.local` and `/api/v1/calendar` while honoring Chatbook's review-first conflict philosophy (never silent last-write-wins data loss).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A new ADR defines the Calendar local-server sync contract, identity mapping, conflict detection/resolution policy (review-first, no silent data loss), journaled durability, and ownership rules for `tldw` vs `provider` items.
- [x] #2 Users can run explicit local-server calendar reconciliation that previews additions, updates, deletes, and both-sides-changed conflicts before applying changes.
- [x] #3 Provider-owned imported items and read-only linked projections never overwrite remote authoritative sources or duplicate across sync cycles, and interrupted applies resume safely without corrupting `LocalCalendarDB`.
- [x] #4 Automated unit and integration tests cover clean bidirectional sync, conflict surfacing and resolution, idempotent re-runs, and crash-resume recovery.
<!-- AC:END -->
