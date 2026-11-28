---
id: TASK-41042
title: "TestV78ToV79Migration pins schema version 80 and a trigger body that later migrations changed"
status: Done
assignee:
- '@claude'
created_date: 2026-11-15 02:03
updated_date: 2026-11-28 22:10
labels:
- follow-up
- architecture-review-2026-10-25
- tests
- database
priority: low
references:
- Tests/ChaChaNotesDB/test_sargable_timestamps.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/ChaChaNotesDB/test_sargable_timestamps.py::TestV78ToV79Migration` asserts that the ChaChaNotes schema is at version 80 after migration. `_CURRENT_SCHEMA_VERSION` is 86 on dev ecad404bd4 (2026-11-15), so three of its tests fail on that number. A fourth, `test_migration_is_idempotent`, fails on a trigger body that a later migration changed.

The class still exercises the v78 to v79 step, but its pins of the final schema state went stale. TASK-36949.2's review saw the same failures on 2026-11-06. The file runs on no PR lane.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The class checks the v78 to v79 step without pinning the current schema version or triggers that later migrations own
- [x] #2 All four tests pass on dev
<!-- AC:END -->

## Implementation Plan

1. Schema is at 89 on the base (cf788f548e), not 86; the same four tests are red (`assert 89 == 80` three times, plus a trigger-body diff from v84->v85's `conversations_sync_update`).
2. Add a helper that reopens the seeded v78 file through `chachanotes_db_at_version(path, 79)`, so only the v78->v79 step runs.
3. Point the four pinned tests at that step: the stamp is 79, a fresh chain to 79 has both new indexes, replaying the v79 file on a v79 database changes nothing, and the v79 stamp and canonical values survive a reopen.
4. Leave the tests of the current readers (ordering golden, due set, keyset, datetime cursor) on the full chain. Review r1 moved the other five (both canonical-value tests, sync events, projection, garbage left alone) to the v79-only reopen as well.
5. Negative control: temporarily break the v79 SQL and show the rewritten tests go red, then revert.

## Implementation Notes

- Stale text: the schema is at 89 on dev cf788f548e, not 86. The same four tests were red there (`assert 89 == 80` three times; the idempotence dump differed in `conversations_sync_update`, which v84->v85 redefined).
- New helper `reopen_at_v79` reopens the seeded v78 file through `chachanotes_db_at_version(path, 79)`, so only the v78->v79 step runs. The four pinned tests now use it:
  - `test_migration_stamps_version_79` (was `..._is_80_...`) asserts the stamp is 79;
  - `test_fresh_chain_to_79_creates_the_new_indexes` (was `..._reaches_80_...`) builds a chain to 79 and checks both indexes;
  - `test_migration_is_idempotent` replays the v79 file on a v79 database, so the triggers compared are v79's own;
  - `test_migration_persists_across_reopen` reads the closed file with raw `sqlite3` (version 79, every `last_modified` canonical). A reopen through `CharactersRAGDB` would rerun an uncommitted step and hide the loss.
- Review r1: five more tests still ran the whole chain, so a later migration could break them: both canonical-value tests, sync events, search projection and garbage left alone. They now stop at v79 too. Only the tests of the current readers (ordering golden, due set, keyset, datetime cursor) stay on the full chain, where a later migration that damages migrated rows should show.
- Red/green: at base, 4 failed / 24 passed; after, 28 passed. Negative control: with the v79 SQL temporarily stripped of `idx_conv_char_lm`, of the conversations UPDATE, and with an unguarded +1 ms flashcards UPDATE, the fresh-79, idempotence and persistence tests all failed on assertions (`'idx_conv_char_lm' in {...}`, a dump diff at the `flashcards` row, non-canonical values). The file was then restored byte for byte.
- Also green: `Tests/DB/test_chachanotes_v79_sargable_migration.py` (imports this module's seeders), `Tests/DB/test_character_conversation_seek_pagination.py`, `Tests/ChaChaNotesDB/test_flashcard_due_boundary.py` (35 passed).
- Review r1 controls, as temporary SQL edits, each restored:
  - `topic_label` UPDATE appended to the v89 SQL: at b1bf9e9beb the sync-events and projection tests failed; after the move all 14 tests of the class pass.
  - The same plus rewrites of `last_modified` and `next_review`: at b1bf9e9beb all five failed; after the move all five pass, and only the four reader tests fail.
  - v79 itself broken: both canonical-value tests and the garbage test fail on assertions with wrong values; the sync-events (`9 == 6`) and projection tests fail with the two triggers left in place.
- Review r1 also closes the two raw `sqlite3` handles with `contextlib.closing`.
- File: `Tests/ChaChaNotesDB/test_sargable_timestamps.py`.

