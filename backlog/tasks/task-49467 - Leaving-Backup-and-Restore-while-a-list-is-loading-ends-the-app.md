---
id: TASK-49467
title: Leaving Backup & Restore while a list is loading ends the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 23:35'
updated_date: '2026-12-26 01:08'
labels:
  - backup
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Settings ▸ Backup & Restore fills **Recovery copies** and **Restored profiles** from a background read. If the user leaves the screen while one of these lists is being filled, the whole app can end with `WorkerFailed: NoMatches("No nodes match '#backup-list-title' on BackupRestoreScreen()")`. Found on 2026-12-25 during TASK-49310 by forcing the timing in a small harness; nobody has reported it from normal use. TASK-45308 guarded this screen against the same kind of crash, but the guard does not notice a screen that is still leaving.

The three credential reviews on this screen (creating a backup, restoring, and a later rollback) can end the app the same way. Each runs in a worker of its own, which that guard does not cover.

Next to the tests of that guard, `Tests/UI/test_backup_restore_destinations.py::test_a_suspended_screen_still_gets_its_summary_update` fails on every run, so it protects nothing.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving Backup & Restore while Recovery copies or Restored profiles is being filled leaves the app running
- [x] #2 Leaving it while a credential review starts or is being filled leaves the app running, and quitting the app at that point ends it without an error
- [x] #3 The same error on a screen that is still open is still raised
- [x] #4 `test_a_suspended_screen_still_gets_its_summary_update` passes with its assertion unchanged
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm in Textual's source which flag tells that a screen is being removed.
2. Write tests that hold the screen in its removal for both lists and the credential reviews, and see each fail on dev's code. Add controls for the open screen.
3. Check that flag in the shared `_deliver`, and give the credential reviews, which do not go through it, the same rule.
4. Repair the helper of the suspended-screen test.
5. Open and leave both lists in the running app.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Leaving Backup & Restore while either list or a credential review is being filled no longer ends the app. The same error on a screen that is still open is still raised.

**Cause.** A leaving screen loses its widgets one by one. Textual 8.2.8 sets `_pruning` on it before the first widget goes, clears `is_attached` after the last, and never sets `is_mounted` back to `False`. The guard from TASK-45308 asked only the last two. In between it took a missing widget for a layout bug and raised the error out of the worker, and that ends the app. The three credential reviews were not guarded at all: each runs in a worker of its own, even when a guarded update started it.

**Fix** (`UI/Screens/backup_restore_screen.py`)
- `_leaving` holds the rule in one place: the screen is `_pruning`, or the app is exiting or closing.
- `_deliver`, the shared path of every background read on this screen, asks it. That covers both lists.
- The decorator `_quiet_when_leaving` gives the three reviews the same rule. It also covers quitting during a review, which raised `MountError` and ended the app with exit code 1.

**Tests**, in `test_backup_restore_setup_entry.py` because CI's UI lane runs that file (no regular job runs `test_backup_restore_destinations.py`)
- `test_leaving_while_a_list_is_filled_never_takes_the_app_down`: both lists, and the review of a later rollback.
- `test_a_late_credential_review_never_takes_the_app_down`: each review starts while the screen is leaving, and one runs while the app quits. The local code review found these cases; the first version of the fix missed them.
- `test_a_missing_widget_on_an_open_screen_still_raises`: the control, for a list and a review.
- All seven crash cases fail on dev's screen file with the reported kinds of error. Taking away `_pruning`, `_exit` or any one of the three decorators fails the matching cases, and dropping every error fails the controls.
- The suspended-screen test failed because the screen loads its summary by itself when it opens, so the hook covered it before the helper had read `app.screen`. The helper now keeps its own reference to the screen. It waits for the summary to be delivered instead of sleeping 0.5 s, because at a load average of 120 the delivery took up to 0.45 s of that, and it asserts that the hook ran. The tests' own assertions are unchanged.
- `lessons-textual.md` has both traps: `is_mounted` never turns `False` again, and a guard around a callback misses a worker that the callback starts.

**Running app** (235x52, scratch profile, real profile and keychain blocked): on the final code both lists were opened and left at once 20 times, by Back and by Escape, without a crash (and 40 times on its first version). With the list slowed down so that Escape hit it while it was being filled, the app survived all four tries. With dev's check it ended with the reported error, for both lists.
<!-- SECTION:NOTES:END -->
