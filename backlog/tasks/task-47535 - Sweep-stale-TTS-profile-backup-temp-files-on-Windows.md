---
id: TASK-47535
title: Sweep stale TTS profile backup temp files on Windows
status: To Do
assignee: []
created_date: '2026-12-17 13:37'
labels:
  - tts
  - backup
  - windows
  - follow-up
dependencies: []
priority: low
references:
  - tldw_chatbook/TTS/profile_backup_sweep.py
  - tldw_chatbook/TTS/profile_repository.py
  - backlog/decisions/126-complete-local-backup-and-recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-47530 sweeps a backup folder's stale `.<backup name>.*.backup` temp files on macOS and Linux. It proves that no process can still use a file with a shared `flock` on the backup's folder descriptor. On Windows a backup holds no folder descriptor, so it takes no lock and runs no sweep, and temp files that an uncertain close left behind stay there, as they did before TASK-47530. A Windows mechanism needs its own evidence, for example whether every handle that may reference the temp file blocks deletion through the whole backup, including the gap between `mkstemp` and SQLite opening the file. It also needs a Windows run to show it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 On Windows, the next backup to a folder after a restart deletes the stale temp files a previous run of the app left there
- [ ] #2 A temp file that a live or retained backup in any process may still reference is never deleted on Windows, shown with a real second process on a Windows run
- [ ] #3 ADR-126's TASK-47530 section is amended with the Windows mechanism and its limits
<!-- AC:END -->
