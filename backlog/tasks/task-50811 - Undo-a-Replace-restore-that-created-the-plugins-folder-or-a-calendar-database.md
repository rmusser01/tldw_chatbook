---
id: TASK-50811
title: Undo a Replace restore that created the plugins folder or a calendar database
status: Done
assignee: []
created_date: 2026-12-26 13:40
labels:
- backup
priority: high
dependencies:
- TASK-49867
references:
- tldw_chatbook/Backup_Recovery/later_rollback.py
- tldw_chatbook/Plugins/backup.py
- Tests/Backup_Recovery/test_created_owner_rollback.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Replace restore, **Review later rollback** is meant to undo it. TASK-49867 made that work for the folders of user data that a restore can create. Two kinds of created data are left.

When a restore on a new computer created the `plugins` folder, the review succeeds, but the rollback then stops with `target_changed`. The user is left with a recovery to finish. When a restore created the calendar database, the review refuses with `local_snapshot_absence_unclassified`, so the restore cannot be undone from the app.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a Replace at the profile's own path created the `plugins` folder, a later rollback either removes it again or is refused by the review, and never stops halfway for recovery
- [x] #2 A plugin service that starts while plugin files are being copied is still detected, and the copy is refused
- [x] #3 A calendar database that a Replace created is removed by a later rollback, or the review's refusal has a documented reason
- [x] #4 Each changed outcome has a test that failed before the change
- [x] #5 `Docs/Backup-and-Recovery.md` describes both outcomes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add both cases to the real-restore tests and see them fail.
2. Find what changes the reviewed `plugins` folder during the rollback, and stop it without losing the check for a running plugin service.
3. Check that the existing proof of created databases fits the calendar, then add the calendar to it.
4. Update the documentation and the list of owners that are not covered.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Both failures were reproduced in real restores first, and both are undone now.

**Plugins (`Plugins/backup.py`).** The suspected cause was right. A restored `plugins` folder has no `runtime.lock`, because backups leave it out. The rollback's safety copy created the file to lock it. The reviewed target covers a folder's members and times, so the next check stopped the rollback with `target_changed`. Deleting the file afterwards would not help, because the folder's times stay changed.

A copy now holds the lock only when the file exists. Without it, the copy leaves the folder as it is, and refuses with `plugin_writers_active` when a lock has appeared by its end. A plugin service creates the lock before it writes anything and never removes it, so one that starts during the copy is still found. The trade-off: the service is no longer kept from starting, the copy is refused instead. This applies to every backup of a folder without the lock.

Opening **Plugins** after the restore creates the lock. The review then refuses with `local_snapshot_absence_unclassified` before anything is touched. The guide says so.

**Calendar (`later_rollback.py`).** `calendar.local` joins the created databases with its installed adapter class. No proof changed. The adapter is declared like the Kanban one: one database at a fixed path, no shared rows. A restore rewrites CalDAV password references in the staged copy, before the file identity is recorded. A separate run with a stored CalDAV password confirmed it: restore, rollback and undoing that rollback all succeeded. The keyring entry that the restore added stays after the rollback, and the guide says so.

**Tests.** The `projects` case of `test_created_owner_rollback.py` now holds a calendar. A new test runs two profiles at one path, one after the other, for the `plugins` folder. Both also undo the rollback. `test_capture_without_a_runtime_lock_detects_an_owner_that_starts` replaces the test that required the copy to create the lock.

These failures are the same on the base commit: 3 in `test_rollback_group_scope.py`, and the `idle` case of `test_progress_wait_fails_only_a_child_that_stopped_using_cpu`.

**Left as it is.** A second Chatbook process that opens Plugins on the same profile while the rollback runs can still make it stop with `target_changed`. The plugin service does not ask for storage admission before it creates its folder and lock.
<!-- SECTION:NOTES:END -->
