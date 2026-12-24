---
id: TASK-48505
title: Refuse an undo that would put a database back beside a stray WAL
status: In Progress
assignee:
- '@claude'
created_date: 2026-12-24 09:30
updated_date: 2026-12-24 09:30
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
- [ ] #1 Finish, Roll back, and the undo inside Replace refuse when a non-empty `-wal` or `-journal` that is not a recorded original lies beside a database they would put back, whichever database it is.
- [ ] #2 The refusal changes no database, keyring entry or recorded step, and leaves recovery pending; once the file is gone, both Finish and Roll back complete.
- [ ] #3 A log that appears after the undo has started stops it before that database is put back; recovery stays pending, and the undo can be resumed when the log came before the move was recorded.
- [ ] #4 An undo still completes with a WAL that is a recorded original, with a WAL beside an original that never moved, and, for a database without a recorded log, with an empty `-wal` or a `-shm` alone.
- [ ] #5 Finish never moves an original away from a log that is its own; Roll back then keeps both.
- [ ] #6 The recovery guide describes the refusals and what to do.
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
