---
id: TASK-46140
title: Start a private SQLite helper again when its own script could not be opened
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 17:10'
updated_date: '2026-12-12 17:18'
labels:
  - sqlite
  - macos
  - flaky
  - follow-up
dependencies:
  - TASK-45990
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45990 made the helper's bootstrap import wait out a refused read. It does not cover an earlier read: the interpreter opening `private_sqlite_helper_entry.py` itself. When macOS refuses that one, Python prints `can't open file '...private_sqlite_helper_entry.py': [Errno 1] Operation not permitted` and exits 2 before any helper code runs. The parent sees the same end-of-file without a reply as before, and the connection fails with `private_sqlite_helper_unavailable`.

Found on 2026-12-12 while verifying the Watchlists follow-ups on dev cc43a46197. Whole Tests/Watchlists runs still lost a few helpers each. Spawning the entry directly 11,292 times with a `close` request lost 12, in two bursts, all with that message and exit status 2. Nothing inside the entry can handle this, so it belongs to the parent that launches it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A helper whose interpreter could not open the entry script is started again within the preparation's existing budget, and the preparation succeeds once the read is allowed
- [x] #2 A script that never opens still refuses the preparation within the five-second budget, and a helper that ran any of its own code is never started again
- [x] #3 Under sustained parallel launches on macOS, no preparation is lost to a refused read of the entry
- [x] #4 ADR-125 records the rule
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Pin the behaviour with launches of the real interpreter on a script path it cannot open (exit 2), and a guard that exit 1 is not retried.
2. In `HelperLease.start`, retry a launch only when the settled child exited with the interpreter's own status 2.
3. Stress the real launch path on macOS and count retries and losses.
4. Propose the rule as an ADR-125 amendment.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`HelperLease.start` now launches through `_launch` and repeats it, after 0.05, 0.1, 0.2 and 0.4 s, when the settled child exited with status 2 (`_EntryNotOpened`, a private subclass of `HelperUnavailableError`). The entry ends with 0 or 1 only, so 2 is the interpreter's own status: no helper code ran, and the request was never read. All attempts share the phase budget computed once at the start. A failed child is reaped and its claim released before the next launch, so the reservation's capacity holds. The shared helper needs no change: when its launch fails, it already hands the call to this path.

**Tests** (`Tests/DB/test_private_sqlite_helper_launch.py`, real interpreters; a missing script gives the same exit as a refused one):
- two unopened launches, then a good one: the preparation succeeds on the third, whether the parent notices at its write or at the reply;
- a script that never opens: refused after the last launch, and no database is created;
- a pause longer than the budget left: `HelperTimeoutError`, and no further launch;
- a helper that exits 1 is launched once.

All but the last fail on dev.

**Cost.** If the entry can never be opened, each connect is refused after about 0.9 s (five launches) instead of one launch, and a caller with a shorter budget sees a timeout instead. ADR-125's amendment states this, since merging approves it.

**Review.** The local Opus review found no Critical or Important issue and five Minor ones, all fixed: a test that could flake on an overloaded machine, the cost statement, a comment in the entry reserving status 2, the two unpinned branches above, and two stale comments.

**Live check** on macOS, 12 threads for 8 minutes through `HelperLease.start`: 35,772 launches, 13 of them refused the entry, and all 35,759 preparations succeeded. Before the change, 12 of 11,292 direct spawns were lost to the same refusal.

The rule extends ADR-125's fallback list, so the amendment there is marked proposed until the owner merges this.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A private SQLite helper whose own script macOS briefly refused to open is now started again inside the preparation's existing five-second budget. Only the interpreter's exit status 2 qualifies, which proves no helper code ran. 35,772 parallel launches met 13 such refusals and lost no preparation.
<!-- SECTION:FINAL_SUMMARY:END -->
