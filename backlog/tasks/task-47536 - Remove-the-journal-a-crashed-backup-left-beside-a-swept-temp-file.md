---
id: TASK-47536
title: Remove the journal a crashed backup left beside a swept temp file
status: To Do
assignee: []
created_date: '2026-12-17 15:05'
labels:
  - tts
  - backup
  - follow-up
dependencies: []
priority: low
references:
  - tldw_chatbook/TTS/profile_backup_sweep.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47530's sweep deletes a crashed run's stale backup temp file, but not a SQLite sidecar left beside it, such as `<temp>-journal`. Its criteria exclude every other suffix. Once the temp file is gone, the sidecar belongs to nothing and stays in the user's backup folder for good. SQLite created it for the app, so it is the app's file, but deleting it needs the same proof that no process can still use it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Whenever the sweep deletes a stale temp file, it also deletes that file's SQLite sidecars (`-journal`, `-wal`, `-shm`) under the same rules
- [ ] #2 A sidecar whose temp file is still present, belongs to a held backup, or does not exactly match a swept temp file's name is never deleted
- [ ] #3 A test with a real crashed backup's leftovers fails before the change and passes after
<!-- AC:END -->
