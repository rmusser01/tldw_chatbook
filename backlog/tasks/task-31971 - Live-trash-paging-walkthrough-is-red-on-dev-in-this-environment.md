---
id: TASK-31971
title: Live trash-paging walkthrough is red on dev in this environment
status: Done
assignee:
  - '@claude'
created_date: '2026-09-07 20:27'
updated_date: '2026-12-12 08:51'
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
Fixed on branch `arch/unlaned-config-reds-2` (TASK-45911), rebased on dev 87e7233194.

**The page-2 RuntimeError is the walk's own.** `_LiveTrashProbe.fail_scope` raises it on purpose, once, so the Trash view shows Retry. It is not a product failure. The walk stayed red for five other reasons. They are listed in the order the walk reaches them; the older ones hid the later ones.

1. **Config signature.** On dev 647f3e6484 the walk stopped with `RecoveryRequired: raw_source_selection_changed`, the signature TASK-45911 covers. Fixed in TASK-45911: the test now calls `select_config_source` and rebinds every loaded module that holds a config function.
2. **Race: page 2's rows.** The applied scope moves to page 2 before the rows remount. The wait accepted any 20 mounted rows, so the row lookup could raise `StopIteration`. The wait now requires page 2's own rows.
3. **Race: the viewer.** The mounted viewer takes the loaded item one refresh after the reader session does. The viewer check could see `canonical_id == ''`. The wait now includes the mounted viewer.
4. **Restore drift (task-31275, 99aad792d2).** The walk asserted that Restore leaves the normal Media page stale and unchanged. Since task-31275 the app's own Trash mutations re-read that page, so `normal.freshness` was `'fresh'`. The walk now waits for the re-read and compares the page with a fresh service read of the same scope.
5. **80x24 drift (TASK-45400.2, 92540a6542).** With no item open, the 80x24 stage now goes to the Items list whole (reader width 0, reader hidden). The geometry helper asserted the reader was always shown. It now asserts the reader is shown when it has width, and hidden with the Items list open when it has none.

**Evidence** (rebased branch, run.sh, `RUN_NO_CONFIG_PATH=1` as in CI):
- With only the Restore fix in, 3 file runs were all red: two at the 80x24 geometry check and one with `StopIteration`. After the geometry and row fixes, one walk run hit the viewer race at 120x35.
- With all fixes, the walk ran green 4 of 4 times on its own, serially.
- Negative control: a scratch plugin made Restore skip the re-read. The walk then failed with "Restore never re-read the normal Media page."

<!-- SECTION:NOTES:END -->
