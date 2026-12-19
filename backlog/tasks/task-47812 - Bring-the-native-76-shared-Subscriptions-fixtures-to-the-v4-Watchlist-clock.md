---
id: TASK-47812
title: Bring the native-76 shared Subscriptions fixtures to the v4 Watchlist clock
status: Done
assignee:
- '@claude'
created_date: 2026-12-19 06:54
updated_date: 2026-12-19 07:07
labels:
- tests
- backup
- dev-red
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
PR #4251 (TASK-47560, ADR-407) moved the Subscriptions schema to v4 by adding five Watchlist clock columns. Since it merged, dev is red in two Backup/DB files that guard native-76 and repaired-77 ChaChaNotes catalogs sharing a file with Subscriptions: Tests/Backup_Recovery/test_chachanotes_native76_compatibility.py (11 failed, 35 passed on dev 09b7580d57; 46 passed at 9408f19d0d) and Tests/DB/test_chachanotes_v77_agent_chat_starts_migration.py (4 failed). The merge queue evicts PRs whose CI runs those lanes. Find out whether the product broke the native-76/77 compatibility contract or the tests still assume the pre-clock catalog, and fix the side that is wrong.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The helper that builds the historical Subscriptions v2 catalog for shared native-76/repaired-77 files produces that exact catalog again under the v4 constructor
- [x] #2 A fresh shared file is expected to carry the v4 Watchlist clock DDL that the Subscriptions recovery policy admits, and the shared native-76 recovery migration is expected to end at stamp 4 with only the stamp and Watchlist DDL changed and the embedded ChaChaNotes stamp untouched
- [x] #3 No comparison is loosened: every exact-catalog and exact-dump assertion stays exact
- [x] #4 Both files pass; the importers of their helpers and the Subscriptions schema tests stay green
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Diff the fresh shared catalog against the pinned one, and check how the product admits v4 shared catalogs (_SUBSCRIPTIONS_CLOCK_PREDECESSORS, _subscriptions_chachanotes_stamps)
2. Follow the TASK-42516 precedent (_v2_subscriptions undoes what today's constructor adds) and #4251's own fixture (Tests/DB/fixtures/subscriptions_v3.remove_clock_columns)
3. Update the two expectations that describe v4 outcomes (fresh shared constructor catalog, shared native-76 recovery dump)
4. Run both files red before / green after, then importers, Subscriptions tests, Architecture, light tier, gates
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Decision: the tests were wrong, not the product. #4251 legitimately advanced Subscriptions to v4 and already registered every v4 shared catalog: `_SUBSCRIPTIONS_CLOCK_PREDECESSORS` maps each v4 catalog to its v3 predecessor, so `_subscriptions_chachanotes_stamps` keeps each embedded ChaChaNotes stamp group. A probe on dev 09b7580d57 showed a fresh shared file differs from `_SUBSCRIPTIONS_TOOL_OVERRIDES_V92_SCHEMAS[1]` only in `CREATE TABLE watchlists`, maps back to that entry through the predecessor table, and gets stamps ((92,),). The native-76 runtime gate in `ChaChaNotes_DB._migrate_from_v76_to_v77` still requires the v2 catalog and stamp, so the native-76/77 contract is unchanged.

Cause: `_v2_subscriptions` rebuilds the v2 catalog that native-76/repaired-77 files shared by running today's constructor and undoing what it adds (TASK-42516 precedent: the source index and the stamp). It did not undo the v4 clock columns. #4251 added `Tests/DB/fixtures/subscriptions_v3.remove_clock_columns` for this and used it in three of its own v2/v3 helpers, but missed this one. So 13 nodes failed because of it: 7 at `_legacy_native76`'s exact-catalog assert, 6 repaired-77 nodes at their own catalog assert.

Changes (tests only):
- `_v2_subscriptions` also calls `remove_clock_columns`. That fixes 9 nodes, and `_legacy_native76`'s exact-catalog assert holds again.
- `test_v77_constructor_catalog_matches_exact_native76_capture[True-*]`: a fresh shared file is expected to equal the clocked catalog that recovery's `_SUBSCRIPTIONS_CLOCK_PREDECESSORS` registers for the v92 shared catalog. Review r1 (Minor): the expectation is read from the registry rather than rebuilt with the product's swap, so the test still proves recovery admits what the constructor builds. Negative control: excluding that catalog from the registry turns both `[True-*]` nodes red.
- `test_subscription_native_catalog_retains_exact_embedded_stamps`: the Subscriptions-owner staged migration now runs v2 to v3 to v4. The expected dump has stamp 4 and the `CREATE TABLE watchlists` line replaced in place, and still compares every other line exactly and in order, the embedded ChaChaNotes stamp included. This follows TASK-42516, which updated this test for the v3 step.

Red/green (macOS, -n 4, both files together): dev 15 failed / 81 passed; after the fixture fix alone 6 failed (the two v4-outcome expectations: stamp VALUES(4) vs VALUES(3), watchlists DDL); after both 96 passed.

Pre-existing, not touched: the native76 file's F401 on `_assert_legacy_queue_quarantine` is a re-export that `Tests/Backup_Recovery/test_restore_plan.py` imports. 24 Tests/Subscriptions nodes fail locally the same way on dev 09b7580d57 and pre-#4251 9408f19d0d; they are not in the CI log.

Files: Tests/DB/test_chachanotes_v77_agent_chat_starts_migration.py, Tests/Backup_Recovery/test_chachanotes_native76_compatibility.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The shared native-76 Subscriptions fixture rebuilds the exact v2 catalog again under the v4 constructor, and two expectations now describe the v4 outcomes the product already admits. Test-only change; 96/96 in the two files.
<!-- SECTION:FINAL_SUMMARY:END -->
