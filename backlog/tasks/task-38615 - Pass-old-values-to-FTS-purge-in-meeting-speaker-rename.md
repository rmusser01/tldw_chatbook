---
id: TASK-38615
title: Pass old values to FTS purge in meeting speaker rename
status: Done
created_date: 2026-11-03 02:53
labels:
- bug
- library
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Library/meeting_speaker_rename.py:390 still calls the media FTS update helper without old values so speaker renames leave stale FTS tokens - the same drift class TASK-38588 fixed at the DB layer. The old row content is available at the call site; a two-argument addition completes the fix.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Rename path passes true old title or content to the FTS purge
- [x] #2 Words only in the old speaker name stop matching after rename
- [x] #3 Regression test covers the rename path
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that `rename_meeting_speaker` calls `MediaDatabase._update_fts_media` without `old_title`/`old_content`, so the external-content FTS5 index never purges the renamed-away speaker's tokens.
2. Add a regression test on a real SQLite media DB: rename a speaker twice, expect the first name to stop matching (direct `media_fts MATCH` and `search_media_db`) and the second to match; check FTS5 `integrity-check` against the content table.
3. Pass the row's title and content (read before the version-checked UPDATE) as the old values.
4. Audit the other `_update_fts_media` callers for the same omission.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Fixed: `tldw_chatbook/Library/meeting_speaker_rename.py` now passes `old_title=row["title"]` and `old_content=row["content"]` to `_update_fts_media`. `row` is read before the transaction, and the UPDATE is guarded by `version = current_version`, so those are exactly the values the row was last indexed with (the helper's 'delete' needs that, or it corrupts the index).

Test: `Tests/UI/test_library_media_speaker_rename.py::test_a_renamed_away_speaker_name_stops_matching_search` (plain and Markdown transcript shapes) builds a real meeting folder and real on-disk SQLite `MediaDatabase` (the file's existing fixtures), renames S1 to `Zanzibarion` then `Quetzalcoatl`, and asserts the first name no longer matches (`media_fts MATCH` and `search_media_db`), the second does, unchanged words and the title still match, and `INSERT INTO media_fts(media_fts, rank) VALUES('integrity-check', 1)` passes.

Other `_update_fts_media` callers (all in `DB/Client_Media_DB_v2.py`): the overwrite paths in `_add_media_with_keywords_impl` (two sites), `update_media_metadata` and `rollback_to_version` already pass old values (TASK-38588); the two that omit them do so by design, per the helper's docstring: `undelete_media` (re-adds an entry `soft_delete_media` purged with `_delete_fts_media`) and the brand-new-row insert in `_add_media_with_keywords_impl`. The rename was the only live-overwrite caller without them; no other module writes `media_fts`.

Evidence (Windows, private-profile runner, base origin/dev 647f3e6484): the new test on dev's code: 2 failed (`assert 1 not in {1}` for `Zanzibarion`); with the fix: 2 passed. `test_library_media_speaker_rename.py`, `test_library_media_viewer_speaker_rename.py`, `test_library_media_actions_target_opened_item.py` and `Tests/Media_DB/test_media_bare_dml_durability.py` with `-n 2`: 46 passed, 6 failed; the same 6 fail on unchanged dev here (5 `RecoveryRequired: raw_source_selection_changed`, the private-profile trap, and `test_speaker_legend_submit_renames_and_refreshes_preview`). Size ratchet 215 passed; ruff gate passed.
- CI follow-up (2026-12-11): the PR's light-tier smoke ran `Tests/UI/test_library_media_speaker_rename.py` (edited here): 3 failed, the same 3 as on dev's own code. Two were `RecoveryRequired: raw_source_selection_changed` in the call phase: `test_presentation_reachability_reflects_meeting_folder` and `test_presentation_never_fetches_content_and_memoizes_per_selection` build the test app and a `LibraryScreen`, which read config through the guarded readers under the per-test config redirect (the cause PR #4134, TASK-45970, open, describes). A module `pytestmark = pytest.mark.bootstrap_profile` fixed them. The third, now `test_speaker_legend_submit_renames_and_keeps_preview`, still failed with the marker and with dev's product file: it asserted the new name appears in the preview pane, which TASK-32811.4 (c3a74cc9a3) deliberately stopped. It now seeds the metadata lines `library_media_state` builds (title, type, age, analysis) and pins that the preview keeps them and never shows the new name, beside its existing label and DB assertions. Locally: 26 passed.
- Scope: the fix applies to new renames only. A recording renamed under the old code keeps its stale tokens: its old speaker name still matches, and FTS5 `integrity-check` still reports the index malformed, even after a later rename, because the later rename's 'delete' removes only the values that rename replaces. Nothing here runs a `media_fts` 'rebuild'; a one-time repair is left as a follow-up.
- Review follow-up (2026-12-11): two more tests on the real database. `test_a_word_of_the_old_name_still_in_the_transcript_keeps_matching` renames S1 to `Zanzibarion Marchetti` and then away, while S2's line still says "Marchetti": `Zanzibarion` stops matching, `Marchetti` keeps matching. `test_a_rolled_back_rename_leaves_the_index_on_the_old_name` makes `_write_meeting_transcript_row` raise after the FTS write: the old name still matches, the new one does not, and `integrity-check` passes. Locally, `test_library_media_speaker_rename.py` with `-n 2`: 28 passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
