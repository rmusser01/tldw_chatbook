---
id: TASK-66197
title: 'Say why a synced folder is refused, with the limit it is over'
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 18:46'
labels:
  - bug
  - library
  - notes
  - sync
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Library, Notes, "Add from files…", "Keep a folder synced", a folder with 1,001 files is refused with "Check failed for a reason Chatbook doesn't recognize. Review the folder and settings, then press Check changes." The reader cannot know that 1,000 files is the limit. The folder walk names its reason, but the text for the page and for the row in Manage sync folders does not know most of the walk's reasons. A folder that grows past a limit later stops syncing, and its row does not say why.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every reason for which the walk can refuse a synced folder gives a message that names the reason and the next step, on the setup page and on the folder's row in Manage sync folders
- [x] #2 A message about a limit gives the number that applied (files, files and subfolders, levels, total size)
- [x] #3 A folder that the running sync stops says why on its row without a click, and the reason is in the log
- [x] #4 No path and no note title reaches a message or the log through this
- [x] #5 A test fails when the walk gets a new reason that has no message
- [x] #6 The user guide names the limits and what counts
- [x] #7 The limits stay as they are
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the real runtime: setup check, automatic pass, start-up pass.
2. Let the walk's error carry the limit it hit, taken from its own bounds, because the total size follows a setting.
3. Add a page sentence and a row phrase for each reason the walk can raise for one folder.
4. Publish the reason with the failed status of a pass nobody pressed for, and show it on the row.
5. Update the guide and check it in the real app with a folder of 1,001 files.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A folder that the walk refuses now says why, in the line on the setup page, on the folder's row in Manage sync folders, and in the line after Apply and Activate.

**What was wrong**
- The walk raises an error with a reason (`max_files_exceeded` and others). Neither text table knew most of these reasons, so both places fell back to the text for an unknown cause.
- A folder that grew past a limit while Chatbook ran was stopped with the bare status `failed`: no reason on the row and nothing in the log. After a restart the same.
- Apply and Activate walk the folder again. A refusal there read "Apply returned an invalid review" and "Activation failed", and the second was not logged.
- A name that sync cannot use (hidden character, space at the end) refuses the whole folder, with the text "Some files in that folder couldn't be read".

**What changed**
- `ImportSelectionError` carries `limit`, taken from the walk's own bounds. The number is not written into the text, because the total size follows `[notes] recovery_capacity_bytes`.
- `library_notes_lasting_sync_state.py`: a sentence and a row text for each reason the walk can raise for one folder. `stopped_sync_row` gives the row its text for a pass nobody pressed for. A connected folder gets advice it can follow: "move out the ones added last", because moving a synced note's file away holds the folder for a deletion review.
- `notes_sync_runtime.py`: a failed pass publishes its reason and limit on the root snapshot and logs the reason code. The state database still keeps only the word `failed`; at start such a folder is listed once more, read-only, in a task of its own that neither start, a Check, a backup nor quitting waits for, to name the reason. It stays stopped until the user presses Check changes, as before.
- `NotesSyncRootRefused` moved to `notes_sync_models.py`, next to the new `named_sync_refusal`, because the runtime file is at its size limit.
- `library_notes_sync_controller.py`: Apply and Activate name the reason.
- Log lines carry the class name and the reason code only. The production diagnostic inventory changed in one statement for that; I read it before I regenerated the file.
- `test_every_refusal_of_a_folder_has_both_messages` compares the walk's own list of codes with both tables. I added a made-up code to the walk to see it fail.

**Checked in the real app** (tmux, 200 x 50, scratch profile, this branch on `dev` f5181ba7aa, 2026-12-29)
- Folder with 1,001 notes: "That folder holds too many files (limit: 1,000). Every file counts, not only notes. Move out what needs no sync, or pick a smaller folder, then Check again."
- Synced folder with 3 notes, then 998 image files added while the app ran: 16 seconds later the row read "⚠ Needs attention · Sync stopped — too many files of any kind there (limit: 1,000); move out the ones added last · Next: Check changes", without a click.
- The same text after a restart, and after a second one. Files moved out, Check changes: "✓ Up to date".
- Folder with Finder's invisible `Icon` file: "A file or subfolder there has a name sync can't use: …".
- The app log of these sessions has the reason codes and no path or file name.

**For the owner: is 1,000 files too low?** The limit is unchanged. It counts every file, not only notes, also `.obsidian`, `.trash` and `Templates`. Seven public note collections, counted through the GitHub API:

| Collection | Files | Notes | Files and subfolders | MB |
| --- | --- | --- | --- | --- |
| kepano/kepano-obsidian | 142 | 103 | 151 | 0 |
| foambubble/foam-template | 121 | 87 | 136 | 30 |
| dwarvesf memo | 466 | 65 | 535 | 26 |
| nikitavoloboev/knowledge | 47 | 6 | 65 | 30 |
| lyz-code/blue-book | 1,341 | 1,123 | 1,380 | 147 |
| obsidian-community/obsidian-hub | 6,760 | 6,592 | 6,829 | 36 |
| obsidianmd/obsidian-help | 12,743 | 6,802 | 13,579 | 1,030 |

Three of the seven are over 1,000 files. One walk took about 29 ms of processor time per 1,000 files on this Mac (279 ms for 10,000). That is the listing only: reading and hashing the notes, and the review page, were not measured above 1,000. Import once and Folder files use the same number.

**Tests:** the new ones failed before the change, and the sync tests around them pass. Two test files fail when they run alone, on untouched `dev` f5181ba7aa too, with `raw_source_selection_changed`. `test_library_notes_sync_controller.py` (168 failures there) now has the marker `bootstrap_profile` for the whole file, like its neighbours, because the pull request check runs each changed file alone. `test_library_notes_files_sync_journey.py` has the same 37 failures with and without this change; with the marker given for one run, 42 of its 44 pass, and the other two patch a name that `library_screen.py` does not have.

In the wide run (1,634 tests of `Tests/Notes`), two source scans in `test_notes_sync_cutover.py` fail, on `dev` too: they name two handlers in `library_screen.py` and one setting read in `library_browse_location.py`. `test_two_spawned_processes_racing_one_root_have_exactly_one_owner` fails most of the time, on `dev` too: with a fresh profile its two processes create the backup control folder at the same moment, and one is refused (`bootstrap_creation_unsettled`). This change does not touch that code.

**Not changed here:** one name that sync cannot use still refuses the whole folder, also for the invisible `Icon` file that Finder makes for a custom folder icon. The message says so now, but it cannot say which file without showing a name.
<!-- SECTION:NOTES:END -->
