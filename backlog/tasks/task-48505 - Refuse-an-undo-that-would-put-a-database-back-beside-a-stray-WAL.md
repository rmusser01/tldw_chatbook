---
id: TASK-48505
title: Refuse an undo that would put a database back beside a stray WAL
status: Done
assignee:
- '@claude'
created_date: 2026-12-24 09:30
updated_date: 2026-12-25 08:35
labels:
- backup
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Undoing an interrupted restore puts the previous databases back at their live paths. If another program opened a restored database in the meantime and died, its `-wal` or `-journal` file still lies there. SQLite then applies that file to the previous database: the undo reports success, but the user's data is silently changed. TASK-48342 covers only a calendar whose CalDAV credential must be remapped.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Finish, Roll back, and the undo inside Replace refuse when a non-empty `-wal` or `-journal` that is not a recorded original lies beside a database they would put back, whichever database it is.
- [x] #2 The refusal changes no database, keyring entry or recorded step, and leaves recovery pending; once the file is gone, both Finish and Roll back complete.
- [x] #3 A log that appears after the undo has started stops it before that database is put back; recovery stays pending, and the undo can be resumed when the log came before the move was recorded.
- [x] #4 An undo still completes with a WAL that is a recorded original, with a WAL beside an original that never moved, and, for a database without a recorded log, with an empty `-wal` or a `-shm` alone.
- [x] #5 Finish never moves an original away from a log that is its own; Roll back then keeps both.
- [x] #6 The recovery guide describes the refusals and what to do.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the damage for the calendar and for another database, with a WAL and with a hot journal.
2. Check for such a log in the shared undo, before its first write and again before each database moves.
3. Check later rollback for the same gap.
4. Update the recovery guide.

ADR required: no
ADR path: N/A
Reason: One more precondition on an existing step; no change to storage, records or authority.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** `_rollback_replacement` moved originals back without looking beside them. The only WAL check sat in the CalDAV remap, so it did not run when no credential changed, nor for any other database. Finish, Roll back and the automatic undo inside `replace()` all reach that code. Shown with the calendar and the research database, and with a hot `-journal` as well as a `-wal`: the undo reported `rolled_back` while a normal open returned the stray value.

**Undo.** `_refuse_stray_sqlite_logs` in `publication.py` raises `rollback_sqlite_sidecar_present`. It runs before the first write, again before each item, and last inside `_begin_move` (or `_move`, for a remapped original) just before the move is recorded. A log that appears after that record is refused by the existing move check.

**Finish.** The first version could trap a user. Finish could move an original away from a log written since the interruption, and the new check then blocked both directions over a log holding that user's own newest rows. `publish_candidate` now refuses first (`publication_sqlite_sidecar_present`), and Roll back keeps both files.

**Accepted.** Folders, recorded originals, a file of such a name that the restore itself published, logs beside an original in place, empty logs, and a `-shm`. A name too long for the file system counts as absent.

**With TASK-48617.** Its early check now covers the log as well. Without that, a hot `-journal` beside a calendar that had not moved was refused only after a new password had been written to the keyring.

**Message.** While recovery is pending, the service replaces every error with the general `recovery_required`. It now lets these two codes through, so the app names the cause and the recovery command line prints the code. The text is short enough for the status box at 80x24.

**Later rollback.** No gap of its own: it runs `replace()`, which records and moves away the current database's logs.

**Limits, older than this change.** A program that keeps the restored database open can still write to its log after the undo; the guide says to close other programs. An unexpected file that appears in the short time between recording a move and making it can block recovery for good (`move_parent_changed`). TASK-49120 covers two rare cases with a remapped calendar whose own log is refused. A leftover empty log beside a database whose own logs were recorded refuses with `rollback_originals_unverified`.

**Evidence.** Without the first fix, 8 of the 13 tests written first failed. With the log check switched off, the three later tests that depend on it fail too. Before the review fixes, 17 rollback, recovery and calendar test files gave 379 passed and 3 failed on the rebased branch (macOS, scratch profile, longer child-process limits). One was the encryption helper's 5 s start-up check on a loaded Mac, and its file passed on rerun. The other two also fail on plain `dev`: TASK-46500, and a test that needs `umask 022`. The new and nearest suites passed again after the fixes. In the real recovery command line, Roll back was refused with nothing written, and completed once the log was removed.

**Review.** Two Opus passes: the whole rebased change, then everything changed since. Every required finding is fixed; TASK-49120 holds the rest.

**Files.** `tldw_chatbook/Backup_Recovery/publication.py`, `replacement.py`, `rollback_credentials.py`, `recovery_service.py`, `Docs/Backup-and-Recovery.md` (also wording left over from the PR 4338 review), `Tests/Backup_Recovery/test_rollback_stray_log.py`, `Tests/Backup_Recovery/test_rollback_credentials.py`, `Tests/UI/test_backup_pause_refusal_status_fits.py`.
<!-- SECTION:NOTES:END -->
