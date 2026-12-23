---
id: TASK-48344
title: Close the calendar store when the app quits
status: Done
assignee:
- '@claude'
created_date: 2026-12-22 22:09
updated_date: 2026-12-23 19:12
labels:
- calendar
- database
- lifecycle
- bug
priority: medium
references:
- tldw_chatbook/app_lifecycle.py
- tldw_chatbook/app_calendar_wiring.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The calendar store joins the registry that lets the quit close a database on every thread, but it is not on the list of stores the quit closes. An ordinary quit therefore leaves the calendar's last rows in its write-ahead log only: 131,872 bytes after opening the Calendar screen once. No rows are lost, because the next start reads the log. A restore's rollback does not: it reads the calendar database without its log, so after an ordinary quit it meets the state that was expected only after a crash. ADR required: no. Reason: one more store in an existing quit step; no contract, storage or dependency change.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After an ordinary quit, a calendar used on the main thread and on a worker thread has no open handle and no rows left in its write-ahead log
- [x] #2 A quit in a session that never opened the calendar neither builds its service nor creates its file
- [x] #3 A calendar write still running at the quit keeps its transaction and commits it
- [x] #4 In the real app, opening the Calendar screen and quitting leaves no calendar write-ahead log
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add the calendar to the existing quit tests for kernel stores, and test the quit through the app's real lazy calendar wiring
2. Expose the opened calendar store without opening it
3. Add it to the quit-time close list, within the module's size row
4. Check an ordinary quit in the real app
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The quit now closes the calendar store too, by the same rules as the seven stores already on its list: only when no thread is using it, never cutting off a running write, and never failing the quit.

`opened_calendar_db` on the calendar wiring mixin returns the store only if the session already opened it. It reads the private slots on purpose: the public `local_calendar_service` property builds the service, and the service's `db` property opens the file, so either would create a calendar in a session that never used one.

The calendar was the only gap of this kind. Six kernel stores join the connection registry; three were on the quit list, and the agent-runs and RAG-indexing stores are closed by their owners. (The four older stores that join it directly are on the list too.) A new test compares the stores that join with the ones the quit tests cover, so the next store that joins and is closed nowhere fails it.

`app_lifecycle.py` is at its size limit (2,180 lines), so the docstring dropped its list of store names, which the code right below it gives.

Files: tldw_chatbook/app_lifecycle.py, tldw_chatbook/app_calendar_wiring.py, Tests/DB/test_sync_log_retention.py (this file runs on a PR lane; Tests/Calendar does not).

Verification (macOS, base origin/dev 106ae994d5):
- Before the fix, the registry test and the new log test failed (two handles left open; 131,872 bytes in the log). A version that used the public properties fails the "never opened" test.
- Real app, scratch profile, by hand (criterion 4 has no test of its own; the tests cover the real `on_unmount` and the app's own calendar wiring separately): opening Calendar gives a 131,872-byte log; after Ctrl+Q only the 131,072-byte database is left, exit code 0. A session that never opened Calendar leaves no calendar file.
- The app's own wiring and quit step: no log after use on two threads, after use on a worker thread only, or after the restore's quit-and-restart. A log left by an older version is folded in when a later session opens the calendar and quits.
- Local code review: nothing critical or important. Its smaller findings added the kernel stores to the test for a read still running at the quit, the test for future stores, and clearer limits.

Limits: a log still stays behind when the app ends before the quit gets to this step (a hard crash, a kill, a closed terminal window, a second termination signal, the quit deadline) or while the calendar is in use. A worker caught between two writes, such as a CalDAV sync, reopens the store: its next write still commits, but into a new log (4,152 bytes measured; it grows with every further write). Committed rows are never lost. But until a later session opens the calendar and quits normally, a restore's rollback can refuse to move CalDAV sign-ins (TASK-48342).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
