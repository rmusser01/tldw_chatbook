---
id: TASK-45400
title: 'Library UX audit 2026-12-06: burn down all 30 verified findings across 3 phased PRs'
status: In Progress
assignee: []
created_date: '2026-12-06 16:35'
labels:
  - library
  - ux-review-2026-12-06
  - umbrella
dependencies: []
references:
  - Docs/QA/library-ux-review-2026-12-06.md
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Why: An independent Senior HCI/UX consultant audit of the entire Library destination (`Docs/QA/library-ux-review-2026-12-06.md`) evaluated every Library subscreen, reader, canvas, and modal via dual-track live headless probing (6 viewports 60x24..220x50, 4 themes + NO_COLOR/ASCII, keyboard/focus/state stress) and deep code/CSS critique. Library scored 23.5/56 overall (18.0/40 Nielsen, 5.5/16 TUI axes) with 30 prioritized findings (7 P0, 13 P1, 8 P2, 2 P3).

Owner delivery plan (2026-12-06):
- PR 1 (`feat/library-ux-p0-fixes`): Parent epic + all tracking subtasks + P0 fixes `TASK-45400.1`..`TASK-45400.7` (`LIB-01`..`LIB-07`).
- PR 2 (`feat/library-ux-p1-fixes`): P1 fixes `TASK-45400.8`..`TASK-45400.20` (`LIB-08`..`LIB-20`), keeping ADR-086/212 5-col grips intact while applying `.library-adaptive-compact` and fixing 80x24/60x24 breakages.
- PR 3 (`feat/library-ux-p2-p3-fixes`): P2/P3 fixes `TASK-45400.21`..`TASK-45400.30` (`LIB-21`..`LIB-30`), with the Media side-by-side Reading Desk companion tracked separately in `TASK-45400.31`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 PR 1 completes and merges all 7 P0 subtasks (TASK-45400.1..7) with regression tests and green preflight.
- [ ] #2 PR 2 completes and merges all 13 P1 subtasks (TASK-45400.8..20) with regression tests and green preflight.
- [ ] #3 PR 3 completes and merges all 10 P2/P3 subtasks (TASK-45400.21..30) with TASK-45400.31 tracked for dedicated Reading Desk companion delivery.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 30 audited findings (`TASK-45400.1`..`TASK-45400.30`) are implemented and verified across the 3 stacked PRs (`feat/library-ux-p0-fixes` PR #4023, `feat/library-ux-p1-fixes` PR #4026, and `feat/library-ux-p2-p3-fixes` PR 3). `TASK-45400.31` (Media side-by-side Reading Desk companion) remains `To Do` for its dedicated follow-up PR per owner ruling.
<!-- SECTION:NOTES:END -->
