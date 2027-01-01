---
id: TASK-69217
title: Chat databases created before 20 August 2026 no longer open
status: Done
assignee:
- '@claude'
created_date: '2026-12-29 16:30'
updated_date: '2026-12-29 22:30'
labels:
- bug
- database
- backup
dependencies: []
priority: high
ordinal: 69217
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since PR 4140 (merged 2026-12-20) the chat database is compared with stored table texts on every start. The stored texts all come from recently created files. A file that was first created before 20 August 2026 holds the same tables with some columns in another place, so it is refused with "unsupported installed catalog". Chats, notes and characters are then missing in the app, and a backup leaves the chat database out. Files from release v0.1.8.0 are affected; v0.2.3 opens them.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A chat database made by v0.1.8.0, or by the dev code of any earlier day that could make one, opens with all chats, messages and notes, and opens again at the next start.
- [x] #2 The same holds for such a file that a dev build of any day since then has opened and left at a version between its own and 101.
- [x] #3 A file with anything unknown in it is still refused and nothing stored in it changes.
- [x] #4 An upgraded old file passes the backup's check, and a backup with it can be made and restored with its chats and notes.
- [x] #5 A test that pull request checks run opens files made by the old code and fails without the repair.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes, as an amendment
ADR path: backlog/decisions/401-converge-native-sync-schema-histories.md

1. Make files with the old code of each day from `git archive`, open them with today's code and with the dev builds in between, and collect every stored text that differs.
2. Store the exact old table texts as further known layouts, whole layouts only.
3. Give the backup's check and the shared Subscriptions check the same layouts.
4. Test with files made by the old code, in a test file that pull request checks run.
5. Compare the live app before and after with a scratch profile, backup and restore included.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`installed_history` compares every stored table text of the chat database. `ALTER TABLE ... ADD COLUMN` writes a column at the end of that text, so a file created before a column was part of `CREATE TABLE` has the same table with another text.

**What real files hold.** The code of 224 days between 2025-05-26 and 2026-08-23 and release v0.1.8.0 each made a file, and dev builds of 221 later days opened five of them step by step. 93 of the 224 were refused on dev. They differ from the stored catalogs only in these ways:

- `conversations` with `console_project_context_json` at the end (files from before 2026-08-20), and `world_book_entries` with `priority` and `regex`, or only `regex`, at the end (before 2026-07-17, and three days after). That gives three whole layouts. A fourth comes from the build of 2025-07-08 (208ab0c757, on a branch that dev took over eight days later): `conversation_world_books.conversation_id` is `INTEGER`, also in older files that this build opened.
- Six old texts of five search triggers. Three of them took a deleted row out of the search index again at every later change. SQLite keeps a row total per index; below zero every write reports "database disk image is malformed". Then step 6 to 7 or 12 to 13 stops, or a chat can no longer be deleted. The wrong total also stays in files whose trigger a newer build already replaced.
- Two timestamp triggers for world books that only the build of 2025-07-08 made. With them SQLite refused every longer text for a world book or its entries.
- A table that a build left out: `sync_conflicts`, `flashcard_templates` or `research_quick_note_owner_proofs`.

**Repair.** The four layouts are stored as further whole catalogs (`CHACHANOTES_OLD_LAYOUTS`) and compared exactly. The tables keep their layout and no user row is rewritten. `repair_early_objects` runs in the opening transaction before the first step, replaces the six exact trigger texts, drops the two timestamp triggers, fills a search index again when its row total is wrong or its trigger was replaced, and adds only those missing tables, still empty. The total check runs on every start and took 1 to 2 ms for 200,000 rows. The step from 76 to 77 compares the whole catalog too and now knows the layouts. The backup's policy and the shared Subscriptions check know the same layouts.

**Second cause of the same refusal.** Restoring a deleted character reinstalled a trigger with other spacing, so the next start refused even a new file. That code is removed: every file now has the current trigger after opening.

**Checked.** 637 files (226 made by old dev code, 78 by branch builds, 333 left by later dev builds, nearly all without user rows) open twice with equal row counts and a clean backup check. A further 444 files with live, deleted and restored rows of eight kinds, for every version at hand from 4 to 101 and also after v0.1.8.0, v0.2.3, the build of 2025-07-08 and two dev builds had opened them, open twice; then every row can be changed, deleted, restored and deleted again. Before the total check, this branch refused 2 of the 164 files that come straight from old code and left wrong totals in 54. Two independent reviews found that fault and the build of 2025-07-08. In the live app with a v0.1.8.0 file (scratch profile, 2026-12-29), dev f5181ba7aa showed "Library source services unavailable" and listed the chat database as unavailable for backup, and left the file unchanged; the branch showed the chat and the note, and the backup was verified. A full backup with the app closed was restored into a new profile with its chat and note.

**Tests.** `Tests/test_smoke.py` (pull request checks run it) opens eight files made by old code and five with a miscounted search index, edits a world book from 2025-07-08, refuses a file with an unknown table, and restores a character. `test_chachanotes_history_restore.py` takes the eight files through the backup and restore checks at 76 and 101, and the release file at 84, 92 and 97 too. `test_chachanotes_history_convergence.py` covers the stored layouts, the shared Subscriptions catalogs, the three added tables and the step from 76 to 77. Each part of the repair was taken out once, and at least one of these tests then failed.

**Not changed.** Eight commits from 2026 on feature branches (a21c93b4a5, 8372533506, 3037b7a5bb, 4438be5274, ee999d3aa7, 0a9e0f7f78, 9174975b00, eec0394a15) used step numbers that changed at the merge. Files made by exactly those commits stay refused, as on dev. An old v75 file has no detached restore step, as on dev. The backup's Subscriptions check does not know the old layouts for one file shared by chats and subscriptions. The mobile import compares column order and would refuse an old layout; no screen reaches it yet.

Changed files: `DB/recovery_core_schema.py`, `DB/chachanotes_history.py`, `DB/ChaChaNotes_DB.py`, `DB/recovery_operations.py`, `Backup_Recovery/core_adapters.py`, `Backup_Recovery/sqlite_validation.py`, ADR-401, `lessons-testing-evidence.md`, the two lists of reviewed code that name `_validate_candidate` and the search index refill (`Tests/DB/test_private_sqlite_inventory.py`, `Tests/Chat/test_console_semantic_mutation_inventory.py` with its page in `Docs/Development`), and the tests with their fixture `Tests/DB/fixtures/chachanotes_old_files.tar.xz`.
<!-- SECTION:NOTES:END -->
