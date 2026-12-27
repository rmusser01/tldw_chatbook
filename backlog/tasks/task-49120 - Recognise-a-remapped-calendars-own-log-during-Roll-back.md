---
id: TASK-49120
title: Recognise a remapped calendar's own log during Roll back
status: To Do
assignee: []
created_date: 2026-12-25 08:35
updated_date: 2026-12-25 08:35
labels:
- backup
priority: low
dependencies:
- TASK-48505
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When a CalDAV password changed after a restore started, Roll back installs a copy of the previous calendar that points to a new keyring entry. Two rare cases then leave the user blocked, and what they see does not help. Both were found in the review of TASK-48505. Nothing is lost in either, but the log can hold the user's newest calendar changes, so removing it is no answer.

- **The copy is already back.** Roll back is interrupted after the copy is in place, and another program then leaves a `-wal` or `-journal` beside it. Finish is no longer possible, and Roll back takes the log for a stray one, because it knows only the raw original. Proved by a run: `-journal` refuses with `rollback_sqlite_sidecar_present` (new with TASK-48505), `-wal` with `credential_sidecar_unprocessed` (older).
- **The previous calendar never moved.** It has a non-empty log of its own when the password changed, so Finish and Roll back both refuse. With a `-wal`, Roll back shows only the general message (`credential_sidecar_unprocessed`).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Roll back completes, and keeps the log, when the remapped calendar is already back in place and the log beside it is its own.
- [ ] #2 A log beside a remapped copy that must still move is refused before anything is written.
- [ ] #3 When the previous calendar never moved and has its own log, the user has a way to complete recovery without losing the changes in that log.
- [ ] #4 A refusal with `credential_sidecar_unprocessed` during recovery tells the user its cause.
<!-- AC:END -->
