---
id: TASK-31971
title: Live trash-paging walkthrough is red on dev in this environment
status: Done
assignee:
  - '@claude'
created_date: '2026-09-07 20:27'
updated_date: '2026-12-13 00:37'
labels:
  - library
  - media
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found during PR N's final review census. `Tests/Live/test_library_media_trash_paging_closeout.py::test_live_real_database_media_trash_walkthrough` is red on dev 45706ae57 locally: the Trash page-2 load raises RuntimeError and the walk's wait times out. It is a collected default-suite test that is not in task-31249's census, so its red hides in whole-suite noise.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The walkthrough passes on dev locally, or is marked with the reason it cannot run here and excluded from the default collection
- [x] #2 The root cause of the page-2 RuntimeError is named in this task
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Fixed on branch `arch/unlaned-config-reds-2` (TASK-45911), rebased on dev e3a25ae404.

**The page-2 RuntimeError is the walk's own.** `_LiveTrashProbe.fail_scope` raises it on purpose, once, so the Trash view shows Retry. It is not a product failure.

**What timed out in September is not known.** This task was filed at dev 45706ae57 (2026-09-07), and the walk was not re-run there. Two kinds of cause below existed then: the Restore drift (99aad792d2, 2026-09-04) and the racing waits. The other two came later: the config signature with #2642 (24094f23d5, 2026-09-16) and the 80x24 rule with 92540a6542 (2026-12-06). The Restore drift fails an assertion, not a wait, so a wait timeout in September would fit one of the races. That was not checked.

**Why the walk was red on today's dev.** The causes are listed in the order the walk reaches them. Each one stopped the walk before the next could show.

1. **Config signature.** On dev 647f3e6484 the walk stopped with `RecoveryRequired: raw_source_selection_changed`, the signature TASK-45911 covers. The fix is in TASK-45911: the test calls `select_config_source` and rebinds every loaded module that holds a config function.
2. **Race: page 2's rows.** The applied scope moves to page 2 before the rows remount. The wait accepted any 20 mounted rows, so the row lookup could raise `StopIteration`. The wait now requires page 2's own rows.
3. **Race: the viewer.** The mounted viewer takes the loaded item one refresh after the reader session does, so the viewer check could see `canonical_id == ''`. The wait now includes the mounted viewer.
   - **Race: the status line** (found in review round 2). The Trash status line repaints a refresh after the controller records the committed delete. The line could still read "List may be out of date." without the deleted title. The wait now includes the painted line.
4. **Restore drift (task-31275, 99aad792d2).** The walk asserted that Restore leaves the normal Media page stale and unchanged. Since task-31275 the app's own Trash mutations re-read that page, so `normal.freshness` was `'fresh'`. The walk now waits for the re-read and compares the page with a fresh service read of the same scope.
5. **80x24 drift (TASK-45400.2, 92540a6542).** With no item open, a stage narrower than list plus work pane goes to the Items list whole (reader width 0, reader hidden). The geometry helper asserted that the reader is always shown.
   - It now accepts a hidden reader (with the Items list open) only at 80x24, the one tested size in that band.
   - At 160x50, 120x35 and 100x30 a hidden reader still fails, and `test_reader_geometry_rejects_a_hidden_reader_outside_the_list_stage_band` pins that.

**Evidence** (run.sh, `RUN_NO_CONFIG_PATH=1` as in CI):
- With only the Restore fix in, 3 file runs were all red: two at the 80x24 geometry check and one with `StopIteration`. After the geometry and row fixes, one walk run hit the viewer race at 120x35.
- With all fixes, the walk ran green 4 of 4 times on its own, serially, and the whole file was green in every PR smoke run after that.
- In review round 2, the file and the walk ran 10 more times, serially:
  - The first run, before the fix, hit the status-line race.
  - Of the 9 runs after the fix, 8 were green. One failed at 80x24 with `HelperUnavailableError` (`private_sqlite_helper_unavailable`, an environment failure on this Mac).
  - The Trash page wait now reports the controller state if it ever times out again.
- Negative controls (scratch plugin):
  - When Restore skips the re-read, the walk fails with "Restore never re-read the normal Media page."
  - When a hidden reader is allowed at every size (the first version of fix 5), the band test fails with `DID NOT RAISE`.
<!-- SECTION:NOTES:END -->
