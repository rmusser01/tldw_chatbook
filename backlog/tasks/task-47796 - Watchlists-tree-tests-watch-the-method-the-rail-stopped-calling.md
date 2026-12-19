---
id: TASK-47796
title: Watchlists tree tests watch the method the rail stopped calling
status: Done
created_date: 2026-12-19 01:01
assignee:
- '@claude'
labels:
- test
- watchlists
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-47560 (#4251) the Watchlists rail reads its watchlists through the bundle service's rail method and falls back to the plain list only when that method is missing. Two tree tests still mock or spy on the plain list, so the failure test never fails a read and the snapshot test counts zero calls. Both fail on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The tree-load failure test fails the rail's actual read and sees the error notice.
- [x] #2 The tree snapshot test counts one call of each read the rail makes.
- [x] #3 Both tests fail on dev without the change and pass with it.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-47560 (065999bfa9) made `_read_tree_data_snapshot` read watchlists via `service.list_rail_watchlists()` when the service has it, falling back to `list_watchlists()` otherwise. `WatchlistBundleService` has it, so the tests' mock and spy on `list_watchlists` were never reached: no read failed, so no notice was shown, and the spy counted 0 calls.

- `test_load_tree_data_failure_notifies_the_user` now makes `list_rail_watchlists` raise; `test_tree_snapshot_owns_complete_aggregate_rows_not_management_cache` spies on it instead of `list_watchlists`.
- Three server-mode tests spy on the local reads and assert each is called 0 times (no local reads in server mode). Their spy lists named `list_watchlists` but not `list_rail_watchlists`, so a local watchlists read would have gone unseen. `list_rail_watchlists` joins all three lists (review round 3).
- Verified 2026-12-19 (UTC) on dev d0ba78b6bb: both failed on dev serially (`notify` never called; the old `list_watchlists` spy counted 0 calls) and pass with the change. At this head, the whole `Tests/Watchlists/test_watchlists_collections_screen.py` gave 128 passed. An earlier run at the same head had 127 passed and `test_the_header_summary_escapes_an_untrusted_source_name` failing: its summary stayed empty for the whole wait, under machine load 20-25. That test uses none of these spies; it later failed 2 of 3 runs alone, then passed 3 of 3 alone on this head and 3 of 3 on dev 9408f19d0d. It is a load-sensitive race this change does not touch.
- Changed: `Tests/Watchlists/test_watchlists_collections_screen.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
