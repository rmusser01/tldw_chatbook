---
id: TASK-48535
title: Settings restore test refuses an unchanged workspaces path
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 19:00
updated_date: 2026-12-24 19:00
labels:
- backup
- tests
priority: medium
references:
- tldw_chatbook/Backup_Recovery/preserved_groups.py
- Tests/Backup_Recovery/test_preserved_absent_scope.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_full_discovered_target_preserves_preferences_without_binding_absent_stores` fails on `dev` (45427609ce, macOS, `umask 077`). It checks a restore of settings only, with all other data kept. `check_preserved_group_paths` stops with `preserved_group_path_changed:workspaces`. The hidden inner error is `owner_path_changed`: an owner of the workspaces group no longer reports the same path evidence when it is discovered again, although nothing was changed. If the test is right, a settings-only restore is refused for such a profile.

On a busy Mac the test stops earlier, because its helper process has a fixed 30 seconds. With a longer limit it reaches the error above.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 It is known which owner reports different path evidence, and why
- [x] #2 A settings-only restore of an unchanged profile passes the check for preserved groups
- [x] #3 The test passes on `dev`, also on a slow machine
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Compare each reviewed row with the row its owner reports on rediscovery
2. Decide whether the test or the app is wrong
3. Fix the cause and cover an absent and a populated legacy mobile folder
4. Remove the fixed 30 seconds from the test's helper process
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The test was right and the app was wrong: a settings-only restore in replace mode was refused for an ordinary, unchanged profile. ADR required: no. Reason: a bug fix inside existing behaviour (ADR-244).

**Cause**

- The row is `db.agent_runs:legacy-mobile` (`<user>/mobile/runs.db`, status `unused`). `db.chachanotes.primary` and `db.workspaces` have the same kind of row.
- No owner reports these rows. The full inventory adds them itself through `mobile_inventory`, also when the folder does not exist. `check_preserved_group_paths` asked only each owner's `discover()`, so the row was missing on rediscovery and it raised `owner_path_changed`.
- The rows came with 40dc6c053a (2026-12-07). `workspaces` was named only because its owner is checked first.

**Fix**

- `preserved_groups.py`: when an owner's own discovery lacks an expected row, the check also asks `mobile_inventory` with the final settings. As in the inventory, an owner's own row wins. Nothing is skipped: a legacy folder that moves, one of its three databases that appears, or a reviewed file that disappears is still refused. As for every other owner, a new file that was not in the review is not noticed. Changed contents are caught by the fingerprint of the preserved files, not by this check.

**Tests**

- `test_preserved_group_paths.py`: new cases with an absent and a populated legacy folder: unchanged, moved, and one store changed, each with the group it is refused for. Five existing tests in this file failed on `dev` for the same cause and pass now.
- `test_preserved_absent_scope.py`: removed the fixed 30 seconds of the helper process. `_run` already watches the whole process tree, stops a hang and ends its children. Its limits are raised from 60 to 150 seconds without CPU use, and from 240 to 600 seconds in all: the test took 77 seconds at a load of about 90, but more than 240 at about 145. The test also runs with a populated legacy folder now, and reads the way staging does.
- The same goes for the fixed 30 or 90 seconds in the six files that run the shared selected-restore script: `test_selective_restore_service.py`, `test_settings_finish.py`, `test_selected_owner_absence.py`, `test_selected_owner_finish.py`, `test_empty_group_restore.py` and `test_registered_root_removed.py`. Each has a pytest limit above the runner's own.

**Checked end to end**

- `test_settings_finish.py[paired]`, in scratch copies with longer limits: `dev` refuses the restore preview with this error; with the fix the restore commits. The reviewer also ran a whole settings backup, restore, rollback and retry with a populated legacy folder: it passed.
<!-- SECTION:NOTES:END -->
