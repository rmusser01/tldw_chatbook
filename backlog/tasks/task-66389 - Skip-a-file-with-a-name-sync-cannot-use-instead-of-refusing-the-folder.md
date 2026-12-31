---
id: TASK-66389
title: 'Skip a file with a name sync cannot use, instead of refusing the folder'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 20:55'
labels:
  - bug
  - library
  - notes
  - sync
priority: medium
dependencies:
  - TASK-66197
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Library, Notes, "Keep a folder synced", one file or subfolder with a name that sync cannot use makes the check refuse the whole folder. Such a name has a hidden character or a backslash, or a space at the start or end. The most likely case is the invisible file that Finder makes for a folder with a custom icon: the user cannot see it, so "Rename it or move it out" is hard to follow. An emoji with a joiner in a note's name is another one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A folder with such a file or subfolder can be checked, activated and kept in sync; everything else in it syncs in both directions
- [x] #2 The review lists the entry as a skipped file, with its name in a form that is safe to show and a text that says why and what to do
- [x] #3 A synced note whose file gets such a name, or whose subfolder does, is not reported as deleted, and syncs again once the name is changed back
- [x] #4 A synced note's file that really is gone still leads to the deletion review, also when such an entry is in the folder
- [x] #5 A file or subfolder that cannot be read still refuses the folder, as before
- [x] #6 No file name reaches the log
- [x] #7 The user guide describes the new behaviour
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Failing tests with the real runtime: setup check, running sync, renamed synced file, renamed subfolder, deleted file beside such a subfolder, subfolder that cannot be listed.
2. Let the folder walk keep the identity of an entry it leaves out because of its name, and of every file below such a subfolder (only for sync, not for Import once).
3. Turn the code into a skipped file in the runtime, held like a link or a file that is too large.
4. Show the name in a safe form on the review page; remove the two texts that said the folder is refused.
5. Update the guide and check it in the real app with an `Icon` file and two notes.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A file or subfolder whose name sync cannot use is now one skipped row in the review, held like a link or a file that is too large. The rest of the folder syncs.

**What decides that a file is not deleted.** The folder walk already gave the identity (device and inode) of a file that is too large. For sync it now does the same for an entry it leaves out because of its name: the file itself, or every file below the subfolder. A synced note whose file has one of these identities is held, so a rename to such a name, or a move into such a subfolder, never becomes a deletion review. A file that is in none of them is still missing and is reviewed. A note that came from the older sync keeps the older fingerprint of its file until its first change, so both are compared (`legacy_identity_digest`).

**Why a subfolder may be skipped.** Because every file below it is known. The look below it follows no links, leaves `.git` out, and counts towards the limits for entries and levels. If any part of it cannot be listed, the entry becomes `nested_unavailable`, and that still refuses the folder.

**A second cause of the same symptom.** A name at the top of the folder with a colon as its second character (Finder's "9/30 standup.md") failed the whole folder with a bare `ValueError`, because sync reads it as a Windows drive. It is now skipped the same way.

**The name on the page.** The model keeps the path as it is on disk: two names can differ only in a hidden character, and a note's file is matched by it. `visible_sync_path` makes it showable: each unusable character becomes its code, as in `Icon<U+000D>`. The log line has counts and reason codes only. The line that says why a migrated folder cannot be activated names only as many entries as fit in 512 characters; three names with emoji went over that, and the page refused its own status line.

**Import once** is unchanged. The walk's keyword `skip_oversized_files` is now `for_sync`, since it stands for more than one rule.

**Files:** `note_import_discovery.py`, `note_import_windows_fs.py`, `notes_sync_runtime.py` (5,122 of 5,123 lines), `notes_sync_reconciler.py`, `notes_sync_filesystem.py`, `notes_sync_legacy.py`, `library_notes_lasting_sync_state.py`, the user guide, `Docs/Architecture/notes-sync.md`, and one row in the backup owner inventory for the new `os.open`.

**Checked in the real app** on 2026-12-29 (this branch on TASK-66197's commit 481979a5f6 and `dev` f5181ba7aa, scratch profile): a folder with `Icon\r`, `one.md`, `two.md` and a subfolder `Team ` was checked (2 safe, 2 skipped as `Icon<U+000D>` and `Team<U+0020>`) and activated. `two.md` was renamed to `two.md ` and edited: no deletion was offered and the note stayed as it was. After the name was put back, the edit arrived. With `two.md` renamed again and `one.md` really gone, the review showed one deletion, for `one.md`. After the review fixes a second run listed `9<U+003A>30 standup.md`, `A<U+FF0F>B`, `Icon<U+000D>` and `Team<U+0020>` beside that deletion. The app log had no file name in it.

**Tests.** The new ones failed before the change. Eight deliberate mistakes in the code (identities not compared, an entry that cannot be listed skipped, the raw name shown, the look below a subfolder not recursive, entries not counted, and so on) each make at least one of them fail. The sync and import tests of `Tests/Notes`, the ones around the page, and all of `Tests/Architecture` were run. What fails there fails on the base commit too: two source scans in `test_notes_sync_cutover.py`, `test_two_spawned_processes_racing_one_root_have_exactly_one_owner`, 37 tests of `test_library_notes_files_sync_journey.py` (with the `bootstrap_profile` marker given for one run only two fail, on a name that `library_screen` no longer has), two of `test_code_identity_ratchet.py`, one of `test_app_string_lookup_census.py`, and `test_no_timer_path_update_defaults_to_layout_true`. `test_boot_scheduled_start_is_not_waited_on` allows 0.3 s and is unsteady on a busy machine, with the old code as with the new. `test_no_path_reaches_the_snapshot_or_the_row` was red on the base as well when its file runs alone (`raw_source_selection_changed`). The PR checks run it because it imports a changed module, so it has the `bootstrap_profile` marker now.

**Local code review:** two passes. The first found that a note from the older sync was still reported as deleted, and the status line that was too long; those and four smaller findings are fixed.

**Not changed here:** the row in Manage sync folders reads "Up to date" while files are skipped, for every skip reason (noted in TASK-34000.2). The guide says so.
<!-- SECTION:NOTES:END -->
