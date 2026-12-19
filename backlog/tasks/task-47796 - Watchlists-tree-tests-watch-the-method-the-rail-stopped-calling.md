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
- Verified 2026-12-19 (UTC) on dev d0ba78b6bb: both failed on dev serially (`notify` never called; `list_watchlists` call_count 0) and pass with the change. The whole `Tests/Watchlists/test_watchlists_collections_screen.py` gives 128 passed.
- Changed: `Tests/Watchlists/test_watchlists_collections_screen.py`.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
