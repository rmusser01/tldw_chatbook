---
id: TASK-48216
title: Research Radar - Fix the pre-landing review findings
status: In Progress
created_date: 2026-12-22 08:00
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/Architecture/subscriptions-watchlists.md
- Docs/User_Guide/watchlists.md
- backlog/decisions/418-research-radar-source-ownership.md
assignee:
- '@claude'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A review of the whole Research Radar change before landing found cases where a busy watch never finishes, paid analysis charges or stops in ways the user cannot see, warnings miss copies of a report, and dialogs crash or drop a confirmed write.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A multi-page window finishes in one check, and a window whose provider total changes on every check still advances.
- [ ] #2 A new watch revisits seven days by default, so papers announced after a weekend are collected.
- [ ] #3 One permanently malformed record cannot block a provider: after three checks it is skipped, counted and reported as incomplete coverage.
- [ ] #4 A due check that makes no request waits for the next interval, and an early Check now does not restart the clock.
- [ ] #5 Deleting a source or item uses an index for every Radar child lookup, in fresh, upgraded and recovered databases.
- [ ] #6 Unchanged evidence keeps only its first and latest receipt, and any change is still kept.
- [ ] #7 One analysis charge sends one request, reasoning models receive and reserve enough output, and three malformed replies in a row stop that watch with a visible reason.
- [ ] #8 Corrections and retractions reach the same paper in every watch, and later warnings appear in kept, cast and tool copies of a report.
- [ ] #9 Ordinary feed reports keep their formatting beside a Radar watch.
- [ ] #10 A confirmed save cannot be cancelled, repeated or left with a stuck dialog, and watchlist names display literally.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no, amends ADR-418 (pages per check, skipped records) and ADR-419 (receipt retention).

1. Reproduce each finding, then fix it in the shared function its callers use.
2. Add one regression per finding.
3. Run the Radar, Subscriptions, Watchlists, DB, recovery and architecture suites and compare failures with dev.
<!-- SECTION:PLAN:END -->
