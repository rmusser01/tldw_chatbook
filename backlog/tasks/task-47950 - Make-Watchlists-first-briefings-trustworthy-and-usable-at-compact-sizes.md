---
id: TASK-47950
title: Make Watchlists first briefings trustworthy and usable at compact sizes
status: Done
created_date: 2026-12-19 22:49
labels:
- watchlists
- daily-briefing
- ux
- scheduling
priority: high
references:
- Docs/superpowers/specs/2026-12-19-watchlists-briefing-follow-up-design.md
- Docs/superpowers/plans/2026-12-19-watchlists-briefing-follow-up.md
- backlog/decisions/407-watchlist-briefing-clocks-and-activation.md
- .impeccable/critique/2026-12-19T22-38-53Z__screens-watchlists-collections-screen-py-46bbea42.md
- Docs/UAT/2026-12-19-watchlists-review.html
updated_date: 2026-12-20 02:07
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Follow up on the merged TASK-47560 journey and the December 19 review. A reader needs to distinguish a saved result from remaining stories, verify where a feed will go, predict whether a scheduled attempt can get news and safely find or stop it later. Keep both clocks and independent polling. The linked design covers the five priorities, all smaller improvements and the intermittent cases. Keep the original work closed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the 26 original IDs has fresh evidence, including the eight partial findings and the still-open no-selection case. All five follow-up priorities and smaller observations have a recorded disposition.
- [x] #2 Completion, no scope, quiet checks, failures and actual schedule state agree across the guide, history, notices and return routes. A stale action cannot redirect a feed or start paid work.
- [x] #3 The supported keyboard and pointer journeys keep focus and consequences visible at 80×24 through 235×52, including after resizing and provider repair.
- [x] #4 Both clocks support a first write or schedule-only path, correct restart and stop, explicit cost consent and independent feed checks without duplicated attempts.
- [x] #5 Updated guides, deterministic regressions, targeted quality checks and a dated walkthrough account for the initially intermittent cases and document any limits.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Track all phases using the linked follow-up plan. Verify each phase against its acceptance criteria and preserve both clocks.

ADR required: no
ADR path: backlog/decisions/407-watchlist-briefing-clocks-and-activation.md
Reason: Applies the existing reader and schedule decisions in ADR-042 and ADR-407 without new persistence or scheduling semantics.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
All four phases and 16 subtasks completed in the dedicated Watchlists worktree. Updated guidance, entry and recovery, destination safety, model and schedule review, reading and return using ADR-042, ADR-323 and ADR-407. Docs/UAT/watchlists-briefing-follow-up.md links all 26 original findings, five priorities, four smaller observations, and four previously intermittent cases to targeted results and synthetic evidence. Both schedules passed with either first choice, keyboard and pointer, restart and stop. Five cold sizes and provider repair passed. Limitations include long Tab-only routes and the independent shared-feed pause action requiring a visible Inspector (verified at 100×42). No live provider calls or full suite.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
