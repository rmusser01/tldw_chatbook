---
id: TASK-48617
title: Check a rollback can start before it writes credentials
status: Done
assignee:
- '@claude'
created_date: 2026-12-23 18:15
updated_date: 2026-12-24 12:55
labels:
- backup
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a restore is waiting for recovery and one of its published files has changed in the meantime, rollback is refused. If a saved password also changed, the refused rollback has by then already saved a new password entry and recorded that rollback was chosen. The unused entry stays in the system keyring, and Finish recovery is refused from then on, even after the changed file is put back.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A rollback refused because a published file, a kept original or a file the restore left alone changed writes no keyring entry and no journal row, for CalDAV and for server credentials, also when it is tried again.
- [x] #2 After such a refusal, Finish recovery is not refused with `rollback_direction_selected`, and it completes once a changed file is put back.
- [x] #3 A rollback interrupted between two file moves, or carrying an older credential plan, still resumes and finishes.
- [x] #4 The check before the first write and the check during the moves share one implementation.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce through `replace` and `recover_replacement`, for the CalDAV and the server credential fixtures.
2. Take the state check out of `restore_alternate` into a read-only helper that names the first move.
3. Run it in `prepare_credentials`, for every artifact, before anything is copied, journalled or written.
4. Cover rollbacks interrupted right after the target was moved away, with and without an older plan.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** `prepare_credentials` and `apply_credentials` ran before anything looked at the live files. Only `restore_alternate`, much later, refused a target it did not recognise. By then a keyring entry existed and `rollback_credentials_planned`, `rollback_credential_applied` and `rollback_started` were journalled, which rules out Finish.

**Fix.**
- `_clearing_move` in `rollback_credentials.py` decides, without writing, which move clears the live target, and refuses a target or kept original it cannot recognise. A missing folder no longer counts as an absent file, because its drive may be disconnected. `restore_alternate` uses it, so the check still runs during the moves.
- `prepare_credentials` calls it for every remapped file before the first copy, journal row or keyring write. It also refuses when any other file is in an uncertain state. A resumed rollback gets the same check, except for a remapped copy that is already in place, which needs no further move.
- The check of tracked folders and the check of files the restore left alone (`safety_sources`, such as kept settings) now also run ahead of `prepare_credentials`, for the same reason.

**Server credentials.** They had the same fault. A changed published targets file left a new keyring entry behind, and so did a changed neighbouring file that holds no credentials, or a second changed password in a resumed rollback. Only a changed kept original of the remapped file itself was already refused in time. All of these are covered now.

**Limits.** Putting a changed file back means undoing the change in the same file, for a kept original or a file the restore left alone also with its old modification time and permissions. A copy restored from a backup is a different file on disk, and Finish and rollback both still refuse it. That is older behaviour. A tracked folder that changed blocks Finish as well as rollback: recovery compares its change time, which nobody can put back. That is older behaviour too. A keyring that can be read but not written still stops a rollback after its plan is recorded. A file that changes between the check and its move is still refused only during the moves. When a file the restore left alone changed, the automatic rollback after a failed restore now stops before it moves the originals back, not after; recovery stays pending either way, and Finish now stays possible. Rollbacks refused by an older version keep their unused entry and their journal rows.

**Tested** (macOS, 2026-12-24, against `dev` 24e8f0bbff). All 50 tests in `test_rollback_credentials.py` pass, and so do the calendar, replacement recovery, abort and staged credential tests. Without the fix, every kind of outside change listed above fails its test on an extra keyring entry, except a changed kept original of the remapped file itself.

**Files.** `Backup_Recovery/rollback_credentials.py`, `Backup_Recovery/replacement.py`, `Tests/Backup_Recovery/test_rollback_credentials.py`, and one hand-made record in `Tests/Calendar/test_local_caldav_db_and_recovery.py` that lacked a field every real record has.
<!-- SECTION:NOTES:END -->
