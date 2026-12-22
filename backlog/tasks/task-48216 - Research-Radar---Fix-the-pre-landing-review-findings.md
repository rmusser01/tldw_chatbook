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
- [ ] #11 The Read view keeps its 44-column reader, except where Feed Items is opened on purpose on a narrow screen.
- [ ] #12 An older Watchlists backup with 5,000 articles still restores through every Radar migration.
- [ ] #13 A kept briefing can be cast when no Subscriptions database is open.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no, amends ADR-418 (pages per check, skipped records) and ADR-419 (receipt retention).

1. Reproduce each finding, then fix it in the shared function its callers use.
2. Add one regression per finding.
3. Run the Radar, Subscriptions, Watchlists, DB, recovery and architecture suites and compare failures with dev.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Every finding was fixed in the function its callers share, with a regression in `Tests/Subscriptions/test_radar_landing_review.py`, `Tests/Watchlists/test_radar_dialog_states.py`, `Tests/DB/test_radar.py` or `Tests/Watchlists/test_watchlists_workbench.py`.

- **Collection:** up to 10 pages per provider and check, three seconds apart. A window whose total still moves is halved. A record that stays malformed for three checks is skipped and counted. New watches offer a seven-day overlap in the form; the model default stays one day so existing trends keep their scope.
- **Storage:** schema v11 adds 10 indexes for the Radar foreign keys. On synthetic data, deleting a 600-item feed beside 7,200 evidence rows took 12.44 s of CPU without them and 0.09 s with them. Unchanged evidence keeps its first and latest receipt.
- **Analysis and reports:** one request per charge, a larger reserved reply for reasoning models, and a visible stop after three malformed replies. Notices apply to the same paper in every watch and to kept, cast and tool copies.
- **Dialogs:** a confirmed write settles before the dialog can close or accept another press.
- **Read layout:** the 20-column reader minimum applied at every width. `needs_compact_reader` now limits it to the narrow Feed Items case. A reader opened on a wide screen keeps its width when the window shrinks.
- **Restore:** every migration step rescanned all rows against one shared step budget, so a v4 backup with 5,000 articles was refused with `sqlite_resource_limit`. Recovery now scans only the source and the result, each with its own budget. The steps match dev's: 556,000 for 5,000 articles.
- **Repository rules:** the Radar record types moved to `Research_Interop/radar_models.py`, because the database layer may import only model modules. The dialogs joined the wide-screen tier. The app services are read as attributes.

The wider test run found the read layout, restore, cast and repository-rule problems, not the review.

Checked on 2026-12-22, rebased on dev `@@DEV@@`:

@@CHECKS@@
<!-- SECTION:NOTES:END -->
