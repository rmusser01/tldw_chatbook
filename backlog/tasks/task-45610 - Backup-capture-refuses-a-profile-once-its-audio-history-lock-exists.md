---
id: TASK-45610
title: Backup capture refuses a profile once its audio history lock exists
status: Done
updated_date: '2026-12-10 05:29'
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
- [x] #1 A capture of a profile whose audio history lock is the empty private file the writer creates is complete and leaves the lock out of the backup
- [x] #2 Anything else at the lock's name (bytes in it, a directory, a symlink, a second hard link) still blocks capture; a wider mode alone does not, since the writer never resets an existing lock's mode
- [x] #3 A detached restore source with the empty lock is accepted, and one with bytes in it is refused
- [x] #4 The three test_complete_roundtrip tests pass on this branch, rebased onto dev
- [x] #5 The persistence producer census row for LocalAudioServicesService._edit_history's open names the lock's owner and exclusion
- [x] #6 A later rollback of a restore that created the audio history file is still accepted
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

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Capture and detached restore now treat the audio history's edit lock like the config and TTS store locks: an exact empty file beside the history is declared by the audio.history owner and left out, and anything else at that name blocks.

- Cause: #4000's lock, `tldw_chatbook_audio_history.json.lock`, was a profile file no owner declared. Capture classified it `unknown` (`unsupported_owner`), and the detached layout refused it as `detached_unknown_content`.
- `Backup_Recovery/config_adapter.py`: one `_empty_lock(item, private=)` check, now shared by `_ConfigLock` (`private=True`, unchanged) and a new `_AudioHistory` owner that reports the lock beside the history.
  - An empty, regular, single-link file is `intentionally_excluded`. Anything else at that name is `unsupported`, and a file that cannot be read is `unavailable`.
  - The audio lock does not require the 0o600 mode or this user's uid. The writer never resets an existing lock's mode, so a copied profile would otherwise block every backup. This is the TTS store lock's rule.
- `Backup_Recovery/detached_layout.py`: the TTS lock check is now a loop over both locks, and the audio lock is in `_declared_layout`'s known names.
- `Backup_Recovery/later_rollback.py`: `_CREATED_OWNER_CLASSES["audio.history"]` now names `_AudioHistory`.
  - The table matches classes by exact type, so the old `_Definition` row would have refused every later rollback of a restore that created the audio history.
  - A new parity test compares every row with `install_adapters()`.
- Census row and owner table updated in `backlog/docs/backup-recovery-owner-inventory.md`. The lesson is in `lessons-testing-evidence.md`.
- Tests:
  - new `Tests/Backup_Recovery/test_audio_history_lock_inventory.py`: the real `LocalAudioServicesService` writer makes the lock. The lock is excluded at modes 0o600 and 0o644; bytes, a directory, a symlink or a second hard link each block.
  - `test_detached_layout.py`: an empty lock is accepted; one with bytes is refused.
  - `test_created_owner_rollback.py`: the parity test above.
  - `test_created_persona_subtree_rollback.py`: the lock is present through restore and later rollback. The restore does not create it, and the rollback does not retire it.
  - The inventory, detached-layout and parity tests each fail against the old code (negative controls run).
- Verified:
  - Before the rebase (acc8d36943 on bc2e80aa78): test_complete_roundtrip ×3, the created-trees rollback and the other targeted backup files, 129 passed.
  - After rebasing onto dev 0e27112fa0: Tests/Architecture, Tests/Backup_Recovery and Tests/Audio_Services at -n 4. Architecture and Audio_Services are green, and the roundtrip, config companion and every changed test file pass.
    - The run's 278 Backup_Recovery reds were rerun as exact node IDs on dev 0e27112fa0 itself and on this branch's head.
    - Dev fails 200 of them. The branch fails the same 200 plus `test_default_profile_service_replacement_and_later_rollback`.
    - That one failed on a UI lookup (`NoMatches #backup-root-0`) after its rollback had succeeded. Alone, it passed 2/2 on the branch and 1/1 on dev.
    - None of the reds comes from this branch.
    - The 200 dev reds predate it; the 12-09 nightly's core shards, at ca3eba3939, did not report them.
  - preflight, `ruff --select F` and `Tests/lint/ruff_gate.py` pass.
<!-- SECTION:NOTES:END -->
