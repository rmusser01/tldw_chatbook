---
id: TASK-45610
title: Backup capture refuses a profile once its audio history lock exists
status: In Progress
created_date: 2026-12-10 01:09
labels:
- backup-recovery
- nightly
- bug
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since #4000 (61c16c1bed, "Serialize local speech history edits across app processes") every local speech-history edit leaves an empty lock file, tldw_chatbook_audio_history.json.lock, beside the history in the profile's data folder. No Backup_Recovery owner declared that file, so a capture preview of any such profile came back incomplete with unsupported_owner and the backup was refused. A detached restore source holding the file was refused the same way, as unknown content. The 12-09 nightly (run 48270950218, dev ca3eba3939) failed three test_complete_roundtrip tests on this, and they still failed locally on dev bc2e80aa78.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 A capture of a profile whose audio history lock is the empty private file the writer creates is complete and leaves the lock out of the backup
- [ ] #2 Anything else at the lock's name (bytes in it, a directory, a symlink, a second hard link) still blocks capture; a wider mode alone does not, since the writer never resets an existing lock's mode
- [ ] #3 A detached restore source with the empty lock is accepted, and one with bytes in it is refused
- [ ] #4 The three test_complete_roundtrip tests pass on dev
- [ ] #5 The persistence producer census row for LocalAudioServicesService._edit_history's open names the lock's owner and exclusion
- [ ] #6 A later rollback of a restore that created the audio history file is still accepted
<!-- AC:END -->
