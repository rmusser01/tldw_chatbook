---
id: TASK-47530
title: Sweep stale TTS profile backup temp files left after an uncertain close
status: To Do
assignee: []
created_date: '2026-12-16 20:58'
labels:
  - tts
  - backup-recovery
dependencies:
  - TASK-47519
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A TTS profile backup writes its copy to a hidden temporary file in the user's chosen backup folder
(`.<backup name>.<random>.backup`, `tempfile.mkstemp` in `profile_repository.py`) and renames it into place. When a
candidate validation fails and its connection's close is uncertain, TASK-47519 keeps that file, because an uncertain
handle may still reference it. Nothing removes it later, not even after a restart. Each such failure leaves one full
copy of the TTS profile store (reference audio included, up to about 512 MiB) in the user's folder.

Owner decision (2026-12-16, TASK-47519; ADR-126 amendment "the backup temp file"): on the next backup to that folder
after a restart, when no process can still hold the handle, the app deletes the stale temp files it created. Until
then the file stays.

Out of scope: a failed restore's `<active>.pre-restore-<ts>-*.recovery.sqlite3` copy, which an uncertain close also keeps, in the profile's own folder. It shares its name with valid recovery points, so a sweep could not tell the two apart.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 After a restart, the next backup to a folder deletes the stale `.<backup name>.*.backup` temp files a previous run of the app left there
- [ ] #2 A temp file that a handle in any running process may still reference is never deleted, including a second instance of the app backing up to the same folder
- [ ] #3 Files the app did not create (other names, other suffixes, other apps' files, symlinks) are never deleted
- [ ] #4 A sweep failure does not fail the backup; it is reported in the diagnostics without the file's full path
- [ ] #5 ADR-126 records how the sweep tells its own stale temp files apart from anything else
<!-- AC:END -->
