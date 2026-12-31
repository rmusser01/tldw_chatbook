---
id: TASK-48378
title: >-
  Dictionary changes that were stored are reported as failed when the history
  file cannot be written
status: Done
assignee:
  - '@claude'
created_date: '2026-12-23 13:20'
labels:
  - roleplay
  - dictionaries
  - data-safety
dependencies: []
priority: medium
---

## Description

Every chat dictionary change is committed to the database first and then recorded in a JSON history file. When that file cannot be written (disk full, no permission, a leftover temporary file) the change is reported as failed although it is stored. In Roleplay, pressing Add again then stores the entry twice. After a Delete or a move the list is not reloaded, and because dictionary entry ids are positions, saving a changed entry can overwrite the one that took its place.

## Acceptance Criteria

- [x] #1 Create, add, update, delete, reorder, import and revert return normally when the change is stored and only the history file could not be written
- [x] #2 The history kept in memory still holds that change, and the next successful write puts it in the file
- [x] #3 A warning says so when it starts (after a delete, or an import that is not selected, when a dictionary is next opened), and the Versions tab says so for as long as the history file is missing recent revisions
- [x] #4 Recovery refusals, and a failed write whose temporary file could not be removed, still raise and keep their evidence
- [x] #5 A write that stores only part of its data never replaces the good file, for dictionaries, personas and every other file written through the same seam

## Implementation Plan

ADR required: no
ADR path: N/A
Reason: error handling inside existing seams; no schema, storage format or ownership change.

1. Reproduce with a full disk, a leftover temporary file and a partial write, for every kind of change.
2. In the shared raw file seam, make a full disk an ordinary write error and finish a partial write.
3. After a commit, treat only an ordinary file error that left nothing behind as "stored, history pending".
4. Say so on the Versions tab.

## Implementation Notes

A dictionary change that is stored is now reported as stored, even when its history file could not be written.

- `_record_history` keeps the new history in memory and logs a warning with the error's name; the next successful write publishes all of it. Before, the change was dropped from the history as well.
- `chat_source_participants.keep_unpublished` decides whether that is allowed. A temporary file that could not be removed, or unresolved resources, still raise and keep their evidence. `RecoveryRequired` is never caught.
- `raw_participants.file` had two faults, for every writer that uses it. A partial write was not noticed, so a cut-off file replaced the good one. For small files a full disk surfaced only on close, which marked the file unresolved. `_WholeFile` writes everything or raises, and the text is flushed before close. A failed flush of a file changed in place is still unresolved, as before.
- `list_versions` returns `unwritten`, and the Versions tab shows a sentence while it is true, with one warning when it starts. A missing permission or a leftover `.json.tmp` lasts across sessions, so a log line alone was not enough. A listing that fails leaves the sentence as it was. A delete, or an import that is not selected, lists no versions, so the warning waits until a dictionary is next opened. The leftover file is not removed: it may be another process's.
- The source is still marked `chat_publication_incomplete`, as before. Reading versions can now set that mark too: a first history record that cannot be written stays in memory instead of raising. Only `_RawParticipant.drain` reads that mark; the running app's backup pause does not.

A Fable review of the first version found that personas publish through their own copy of the write code, and that a lasting cause had become silent. Both are fixed. A second pass over the rework found nothing above Minor; those points are fixed too. A third pass, on the commit, found only wording.

Modified: `Backup_Recovery/raw_participants.py`, `Backup_Recovery/chat_source_participants.py`, `Character_Chat/local_chat_dictionary_service.py`, `UI/Screens/personas_screen.py`, `Widgets/Persona_Widgets/personas_dictionary_detail.py`, their tests, the dictionaries guide page, the diagnostic inventory (one new warning; it logs only the error type) and the backup owner inventory (`_WholeFile.write`).

Checked in the real app on a scratch profile (2026-12-23, branch cut from dev e476f17315): with a leftover `.json.tmp`, Add stored the entry once, the warning appeared, and the Versions note stayed after View. After the file was removed, the next Add wrote all seven revisions and the note went away.

Checked again after the rebase onto dev 3a6d7d8a90 (2026-12-31): a deleted dictionary gives no warning, opening the next one does, and the next save with the file unblocked wrote every revision and removed the note.

Known limit: if the app closes before a write succeeds, those changes are missing from the version history. The dictionary itself is not affected.
