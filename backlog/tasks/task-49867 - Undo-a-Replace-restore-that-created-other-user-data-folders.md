---
id: TASK-49867
title: Undo a Replace restore that created other user data folders
status: Done
assignee: []
created_date: 2026-12-26 07:05
updated_date: 2026-12-26 11:20
labels:
- backup
priority: high
dependencies:
- TASK-49612
references:
- tldw_chatbook/Backup_Recovery/later_rollback.py
- Tests/Backup_Recovery/test_created_owner_rollback.py
- Tests/Backup_Recovery/test_later_created_destinations.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After a Replace restore, **Review later rollback** is meant to undo it. TASK-49612 made that work when the restore created the `chat_dicts` folder. It still refuses with `local_snapshot_absence_unclassified` when the restore created another folder of user data, such as saved themes or image styles. The safety copy itself is sound, but the user cannot use it from the app.

Files that a restore adds to a folder the profile already had are not part of this task (TASK-41706).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every data owner that keeps its data in a folder is either undone by a later rollback after a Replace created that folder, or has a documented reason why the review still refuses
- [x] #2 Each newly covered owner has a test that failed before the change
- [x] #3 A created folder that was replaced, or whose members changed after the restore, is still refused and left as it is
- [x] #4 A created folder beside a configuration file that another profile's configuration shares is refused and left as it is, as created files already are
- [x] #5 An empty created folder is accepted only for owners whose folder the app can leave empty
- [x] #6 `Docs/Backup-and-Recovery.md` describes which created folders a later rollback removes and which it refuses
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. List every installed owner that declares a folder, and reproduce the refusal per owner in real restores: into another profile, and on a new computer at the same path.
2. Add failing tests, then let the existing proof of created folders cover the owners, each with its installed adapter class.
3. Apply the existing refusal for shared config folders to created folders as well.
4. Decide per owner whether an empty created folder can occur.
5. Update the documentation, and name the owners that stay refused with the reason.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Real restores confirmed the refusal for every folder owner that a Replace can create. The review ended in `local_snapshot_absence_unclassified` each time. They all undo now.

**Created folders (`later_rollback.py`).** The owners below join the created folders that the existing proof covers: same folder identity, exactly the restored members, the installed adapter class and the profile's own activation record. The proof itself is unchanged.

| Owner | Folder | May be empty |
| --- | --- | --- |
| `ui.themes` | `themes` | yes |
| `generation.styles` | `image_generation_styles` | yes |
| `generation.assets` | `generated_images` | yes |
| `subscriptions.assets` | `briefing_audio` | yes |
| `workspaces.change_tracking` | `change_review` | yes |
| `chunking.templates` | `chunking_templates` | yes, after its last file is deleted |
| `rag.definitions` | `rag_profiles` | yes |
| `rag.projections` | `chromadb` | yes, the service makes it before its first use |
| `persona.assets` | `persona_visual` | yes, a cancelled pack import leaves only folders |
| `recovered.media` | `recovered_media` | no, it always holds its catalog |

`chatbooks.archives` was covered already, but not when empty. Opening the Chatbooks screen makes that folder.

**Four more problems, found by running the whole undo.**

- The safety copy took the folder's rows from the raw proof. Those rows lack the installed IDs and dependencies, so persona artwork stopped the rollback after a successful review, with `target_changed`. The proof still reads the folder itself. The safety copy then keeps the reviewed inventory's rows for the same members.
- The inventory lists the absent `-wal` and `-shm` files of the recovered media catalog. The plan kept them while it removed the folder around them, and the rollback stopped with `publication_preserved_overlap`. Absent ones now go with the folder, and the safety capture (`replacement.py`) skips them. One that exists is still refused.
- The search index depends on its source databases. When the restore had created one of those too, the plan builder refused with `shared_scope_expansion_required`, because the created data joins the removals only after it. The builder (`restore_plan.py`) now gets the created paths. The same dependency check still runs on the complete list of removals afterwards.
- The refusal for a config folder that two profiles share covered created files only. It now covers created folders too, such as `themes`.

**What still refuses, or cannot occur.** `_NOT_CREATED_OWNERS` in `test_created_owner_rollback.py` gives the reason for every other data owner, and a test fails when a new data owner has none. For the owners named in the request:

- `tokenizers.custom`: a Replace refuses to create the folder, because the default config folder holds the recovery records.
- `skills`: a Replace refuses a profile without the folder.
- `plugins`: restores only to its own path. There the review succeeds, but the rollback stops with `target_changed`. Not changed here.
- `calendar.local` is a database, not a folder. A real run still refuses it.
- `citations.records_choice` cannot be restored at all today: a backup that includes the saved answer fails with `invalid_capture_byte_limit`. Not changed here.

Files added to a folder that the profile already had still refuse (TASK-41706).

**Tests.** `test_created_owner_rollback.py` restores and undoes the folders in its `databases`, `library`, `projects` and `tools` cases, and checks that each created folder is gone. The `projects` and `tools` cases also undo the rollback and compare the folders' contents, which proves the safety copy. The search index part needs `chromadb` and is left out without it. The CI job that runs this file does not install it, so that part runs only locally for now. `test_later_created_destinations.py` covers one empty folder per owner, except `persona_visual`: its fixture cannot hold that folder at the installed path, so the `library` case covers it.

TASK-41720 described the same gap and is closed with this one.
<!-- SECTION:NOTES:END -->
