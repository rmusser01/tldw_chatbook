---
id: TASK-48426
title: Research Radar - Fix the merge-gate review findings
status: In Progress
created_date: 2026-12-23 17:50
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/User_Guide/watchlists.md
- backlog/decisions/418-research-radar-source-ownership.md
assignee:
- '@claude'
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The review that gates PR 4323 found that a watch can pause itself in server mode, that one bad record can hold up a provider in every later window, that a busy watch falls further behind with the default settings, and that several report and form texts are wrong. CI also failed on a file picker that crashes when it is answered before it has finished opening. Several unrelated branches hit the same crash.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A check that the real runtime policy denies waits for the next interval, records no failure and never pauses the watch.
- [x] #2 A malformed Crossref or OpenAlex record of any shape can be skipped, and a skipped record does not hold up later windows. An unreadable arXiv journal DOI is ignored.
- [x] #3 Finding the stored item for a collected record does not read the whole history of the watch.
- [x] #4 A new watch keeps up with 40 papers a day per provider, Runs says what to change when pages keep remaining, and changing only the page size keeps the completed dates.
- [x] #5 A reopened report keeps a reviewed comparison that two watches share, and the app's withheld message is not labelled as model text.
- [x] #6 Trends give no direction when the previous period has fewer than three matches, and the stop after three malformed replies follows the order in which they finished.
- [x] #7 Control characters in provider titles, authors and abstracts are removed before they are shown or stored.
- [x] #8 A file picker dismissed while it opens does not end the app.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no, amends ADR-418 (skipped records and page size changes).

1. Confirm each finding in the code.
2. Fix it in the shared function and add a regression that fails on the old code.
3. Rebase onto dev and run the Radar, briefing, picker and repository checks.
<!-- SECTION:PLAN:END -->
