---
id: TASK-49310
title: Recovery copies list prints raw internal ids as each copy's coverage
status: Done
assignee:
  - '@claude'
created_date: '2026-12-25 21:35'
updated_date: '2026-12-25 22:15'
labels:
  - backup
  - ux
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Settings ▸ Backup & Restore ▸ **Recovery copies** printed what each copy covers as a raw Python tuple of internal ids, one pair for every saved file or folder. One real copy of a profile with 130 skills had 262 pairs, which printed as about 57,000 characters. The ids filled the screen many times over, so the list and its buttons were hard to use. Found on 2026-12-24 while checking PR 4398 (TASK-48861) in the running app.

A user choosing a copy needs to know which kinds of data it can bring back, by the names the other backup reviews use.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each entry's Coverage line names every kind of saved data the copy covers once, by the labels the other backup reviews use, and shows no internal id
- [x] #2 A copy whose contents are not known without opening it says so, and does not read as covering nothing
- [x] #3 Kinds of data that share one database file are all named: a copy of the notes database says "Notes and chats"
- [x] #4 The rest of the entry and its buttons are unchanged
- [x] #5 The backup guide explains the line
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Check how the ids of every kind of data look in recorded copies, not only in the skills copy the report came from.
2. Write the tests first: the list with several items of two kinds, the list with empty coverage, and a real copy of a database that several kinds of data share. See each fail on dev's code.
3. Render the line through `owner_label`, each kind once.
4. Take the owners of a shared database from the copy's own database records.
5. Update the guide and look at the list in the running app with a real copy.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Summary.** In Settings ▸ Backup & Restore ▸ Recovery copies, each entry's Coverage line names every kind of saved data once, through `recovery_service.owner_label`, for example "Coverage: Skills". A copy whose operation log names no covered data says "unknown until you inspect this copy". An entry that cannot be inspected says "unknown". The rest of the entry and its buttons are unchanged.

**Kinds that share one database.** Notes, chats, attachments, note sync settings, quizzes and study progress live in one SQLite file. The operation log's coverage map pairs each file with one id, so most of these kinds had no id of their own. Of 159 recorded copies left by test runs, 74 held the notes database, and in 64 of them no id said so. `_copy_evidence` now adds the owners from the copy's own database records (`sqlite_groups`), which the log's validation requires for every saved database.
- `RecoveryCopy.coverage` keeps its type and every earlier pair. Its other readers are Personal Context's check whether a copy may still need an old key, which extra pairs can only make keep the key, and the JSON of `tldw-cli recovery copies`, which now lists the added ids.
- The line reads only the ids of the saved originals. The other id of each pair can come from the restored backup, so it could name a kind that the copy does not hold.
- Files that a copy holds only for safety, such as the settings file in a Replace of selected groups, are not named: a later rollback leaves the live file in place.

**Checked in the running app** on 2026-12-25 at 235x52, with a scratch profile, dev at 4588596edd and this branch. The profile held two real copies: a Replace of notes, skills and workspaces, and a Replace of skills only.
- On dev, raw ids filled 28 of the 52 rows, and none of the six copy buttons was on screen. On this branch both copies and all six buttons fit on one screen.
- The first copy's line named nine kinds, and so did the unlocked copy's Contents line. Contents also lists "Profile settings", which that copy holds only for safety, and "Credentials", which every copy made by a Replace carries.
- An operation log that cannot be read showed "Coverage: unknown".

**Tests.** The three list cases and the shared-database test fail on dev's code. So does the list test on this branch's first version, which also read the first id of each pair. The list test is in `Tests/UI/test_backup_restore_setup_entry.py`, because the pull request job runs that file and not `test_backup_restore_screen.py`.

**Correction to the report.** A later rollback's own copy has normal coverage. Empty coverage comes from the copies of the legacy mobile history consolidation, from a Replace that overwrote nothing, and from operation logs that cannot be read.

**Files.** `tldw_chatbook/UI/Screens/backup_restore_screen.py`, `tldw_chatbook/Backup_Recovery/recovery_copies.py`, `Tests/UI/test_backup_restore_setup_entry.py`, `Tests/Backup_Recovery/test_recovery_copies.py`, `Docs/Backup-and-Recovery.md`.
<!-- SECTION:NOTES:END -->
