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
- [ ] #4 The three test_complete_roundtrip tests pass on this branch, rebased onto dev
- [ ] #5 The persistence producer census row for LocalAudioServicesService._edit_history's open names the lock's owner and exclusion
- [ ] #6 A later rollback of a restore that created the audio history file is still accepted
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
(Written after the first implementation pass; the steps the work followed.)
1. Reproduce the three test_complete_roundtrip failures locally on dev and print the unknown inventory item (found: data/<user>/tldw_chatbook_audio_history.json.lock).
2. Trace the file to its writer (61c16c1bed, #4000) and to how other lock siblings are owned (_ConfigLock, _HookPermissions, the TTS store's lock).
3. Report the lock from the audio.history owner's discover through one shared exact-empty-lock check; accept it in the detached layout as the TTS store's lock is accepted.
4. Find every exact-type table of installed owner classes the adapter swap touches (later_rollback._CREATED_OWNER_CLASSES) and pin them with a parity test.
5. Prove each change with a test that fails without it: inventory.discover on a profile the real writer edited, lookalikes, detached layout, parity, and the created-trees rollback with the lock present.
6. Update the census rows and owner table; record the lesson.
<!-- SECTION:PLAN:END -->
