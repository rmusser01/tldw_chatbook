---
id: TASK-47560
title: Guide the first Watchlists briefing and support fixed local times and rolling
  intervals
status: Done
created_date: 2026-12-16 18:52
labels:
- watchlists
- daily-briefing
- ux
- scheduling
priority: high
references:
- Docs/superpowers/specs/2026-12-16-watchlists-daily-briefing-design.md
- Docs/superpowers/plans/2026-12-16-watchlists-daily-briefing.md
- backlog/decisions/407-watchlist-briefing-clocks-and-activation.md
- .impeccable/critique/2026-12-16T18-45-39Z__screens-watchlists-collections-screen-py-46bbea42.md
updated_date: 2026-12-16 22:48
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Track the four phases of the December 16 first-use review. A new local user should see a useful first result, choose either a daily local time or an elapsed interval, and return to read or stop the briefing without confusing feed polling with generation. The linked plan maps findings 01–26 to independently verifiable work. Coordinate with the parallel Watchlists work in TASK-46172 before changing shared surfaces.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The first-use journey covers all 26 findings with evidence for both keyboard and pointer use, including safe cancellation of any paid work.
- [x] #2 A named Watchlist can produce a first text brief or explain a quiet feed, with recoverable source and model failures.
- [x] #3 Fixed daily and rolling schedules survive restart and editing with independent feed polling, explicit consent, correct local previews and no duplicate scheduled attempts.
- [x] #4 A user can find, inspect and stop either schedule without losing history. The guide and verification record cover both routes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Track the four phases in Docs/superpowers/plans/2026-12-16-watchlists-daily-briefing.md. Review the 26 findings against the linked evidence, both scheduling modes and remaining release gates.

ADR required: no
ADR path: backlog/decisions/407-watchlist-briefing-clocks-and-activation.md
Reason: The clock and activation decision is already recorded for this project. This card consolidates the implementation evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Phases 1–4 are implemented in the shared checkout. Docs/UAT/2026-12-16-watchlists-first-briefing.md records the 26 findings, separate daily and rolling walkthroughs, and focused recovery checks. See ADR-407 and ADR-042. No participant study or live model call was used.

All 20 subtasks met their acceptance criteria. Ruff lint and formatting passed for 119 Python files. Both app journeys and the outstanding test modules passed across runs. All 282 size checks passed on the base revision with this change set applied. Five unrelated files exceed their budgets in the shared checkout. The separate live-provider dependency remains outside this closeout.

See [four-phase verification](../../Docs/superpowers/plans/2026-12-16-watchlists-daily-briefing.md#four-phase-verification) for final lint, format, test and repository results under ADR-407.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
