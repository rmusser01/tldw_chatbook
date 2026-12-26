---
id: TASK-49612
title: Undo a Replace restore that created the chat dictionaries folder or restored voice files
status: Done
assignee: []
created_date: 2026-12-25 21:40
updated_date: 2026-12-26 00:30
labels:
- backup
priority: high
dependencies:
- TASK-48975
references:
- tldw_chatbook/Backup_Recovery/later_rollback.py
- Tests/Backup_Recovery/test_rollback_restored_run_files.py
- Tests/Backup_Recovery/test_rollback_publications.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Replace restore, **Review later rollback** is meant to undo it. It refuses with `local_snapshot_absence_unclassified` when the restore created the profile's `chat_dicts` folder, also an empty one. The safety copy itself is sound, but the user cannot use it from the app.

Restored voice files go to an `inert-…` review folder outside the profile, as restored agent run files do. From the code, they should meet the same refusal; that has to be checked with a real restore.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A later rollback succeeds after a replacement that created an empty `chat_dicts` folder
- [x] #2 A later rollback succeeds after a replacement that created a `chat_dicts` folder with dictionaries, and the folder is gone afterwards
- [x] #3 A later rollback succeeds after a replacement that restored voice files, and the review folder of those files is left as it is
- [x] #4 A created `chat_dicts` folder that was replaced or whose members changed after the restore is still refused, and so is a folder that is not exactly the review folder of voice or run files
- [x] #5 `Docs/Backup-and-Recovery.md` describes the behavior, also that dictionaries added to a `chat_dicts` folder the profile already had are still refused
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each refusal over the real service: an empty and a filled `chat_dicts` folder, and voice files.
2. Let the existing proof of created folders cover `chat.dictionaries`, with its installed adapter class.
3. Let `_rollback_publications` leave the review folder of voice files to the user, as it does for run files.
4. Test the refusals that must stay, remove the workaround in the existing test, and update the documentation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All three refusals were real. A backup, a Replace into a profile without the data, and the rollback preview ended in `local_snapshot_absence_unclassified` for an empty `chat_dicts` folder, for a filled one, and for voice files. The voice restore made one review folder per saved voice folder and one for the single file `kokoro_voice_blends.json`.

**The `chat_dicts` folder (`later_rollback.py`).** `chat.dictionaries` joins the created folders that the existing proof covers: same folder identity, exactly the restored members, the installed adapter class and the profile's own activation record. It is the only one that may be empty, because the app makes the folder at start. An empty folder has no file to read, so the second check under the held session is now tied to the folder and not to its files.

**Voice files (`later_rollback.py`).** `_rollback_publications` leaves the review folder of `tts.voices` alone, as it does for run files. A saved single file has a synthetic archive root, which this one branch now accepts too. The proof is otherwise the same: one owner for all members, the generated folder name, and no overlap with any known storage path.

**What still refuses, on purpose.** Dictionaries that a restore added to a `chat_dicts` folder the profile already had. This was seen in a real run. It needs a proof for files nested in an existing folder, which is the open work of TASK-41706 for chatbook archives. The documentation names both.

**Seen on the way, not changed here.** Other data kept as folders is in none of the created-owner lists either, so a rollback after a restore that created it should refuse the same way: `chunking.templates`, `generation.styles`, `ui.themes`, `tokenizers.custom`, `skills`, `plugins`, `subscriptions.assets` and others. A real run with a created `themes` and `image_generation_styles` folder did refuse; the rest was only read in the code.

Tests: `test_rollback_restored_run_files.py` no longer creates the folder in `profile()`, restores an empty and a filled `chat_dicts` folder, and has a new `voice-files` case. `test_rollback_publications.py` covers which voice folders are left alone, and `test_later_created_destinations.py` an empty created folder that is removed, and one that is refused after a change.
<!-- SECTION:NOTES:END -->
