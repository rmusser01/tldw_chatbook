---
id: TASK-39101
title: 'The Roleplay header reads Characters 0 over a failed Characters read'
status: Done
assignee:
  - '@claude'
created_date: '2026-11-06 09:00'
labels:
  - roleplay
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
When the Characters read fails, the Roleplay header shows "Characters — who the AI plays · 0", which tells the user they have no characters when the read actually failed. It exists on dev today; this task's PR does not fix it. Found by the Roleplay B2b follow-up burn-down (2026-11-05), observed on dev.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A failed Characters read shows a failure state in the header and list, not a zero count
- [x] #2 A test pins the failed-read header text
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Confirm on origin/dev that `PersonasScreen._purpose_line_text` ignores `_character_list_failed` (the list title and centre guidance already read as failed).
2. In Characters mode with a failed read, show "(?)" in place of the count, the same failure marker the list's border title uses, with no net lines in `personas_screen.py` (PR #4033 moves that file's ratchet row) and no change to `roleplay_frame_state.py` (#4033 edits `purpose_line` there).
3. Add a mounted test that fails the real character count read and asserts the painted header and list title; update the existing stale-page test that pinned "· 0" after its failed reload.
4. Update the Roleplay User Guide's purpose-line bullet.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`PersonasScreen._purpose_line_text` (`tldw_chatbook/UI/Screens/personas_screen.py`) now passes "(?)" as the Characters count while `_character_list_failed` is set, so a failed read shows "Characters — who the AI plays · (?)" instead of "· 0". "(?)" is the failure marker the list's border title already uses ("Characters (?)", documented in the Roleplay User Guide); the centre pane already showed the load-failed guidance, so the list half of AC #1 held on dev. The change is net zero lines (no ratchet row moves) and leaves `roleplay_frame_state.purpose_line` alone, because open PR #4033 edits that function and its context; the count travels through it as a string, so its `int | None` annotation is now narrower than one caller's value.

Tests (`Tests/UI/test_personas_workbench.py`):
- New `TestWorkbenchShell::test_header_purpose_after_a_failed_character_read_claims_no_count` mounts the screen with `count_character_page` monkeypatched, at the screen's seam, to a stub that raises `sqlite3.OperationalError`. It waits (bounded, `wait_for_condition`) for the list's title to read "Characters (?)", then pins the purpose line. The title is the thing to wait on: the failed flag and the purpose line change in one step, but `update_rows` awaits its status rows before it writes the title.
- New `TestWorkbenchShell::test_header_purpose_over_an_empty_library_still_reads_zero`: a library that loads with no characters still reads "· 0", not "(?)" (it waits for the "Characters 0" title, so it checks a landed read).
- `TestServerCharacterSourceIsolation::test_mid_render_invalidation_clears_partial_stale_character_page` pinned `"· 0"` in the header after its failed reload (the defect itself); it now pins the "(?)" line.

`Tests/UI/test_roleplay_item_list_app.py::test_a_failed_character_read_shows_the_recovery_row_and_retry_reloads` now also pins the header: "(?)" over the failure, then "Characters — who the AI plays · 349" once Retry has reloaded the list.

After review (2026-12-12, branch head b1720a782e, private-profile runner, `-n 2`): with `PersonasLibraryPane._sync_status` slowed by 0.15 s in a scratch plugin (removed), the old wait on `_character_list_failed` failed 3 of 3 (`'None' == 'Characters (?)'`: the title was not yet written) and the title wait passed 3 of 3. The four new or changed tests together, 8 copies: 32 passed. Both whole files once: 627 passed, 7 failed. Run alone, 5 of those 7 passed: `TestSearch::test_mode_switch_clears_search`, `test_mounted_partial_save_names_failed_domains_and_offers_retry_stay`, `test_mounted_aggregate_discard_and_stay[#roleplay-draft-discard-continue-True]` (its worker crashed in the full run, "node down: Not properly terminated"), `TestConversationsPanel::test_task_31243_real_pilot_preview_back_and_focus_evidence[size1]` and `TestPreviewIntegration::test_delete_selected_character_resets_speaker_label`, all in `test_personas_workbench.py`. `test_resize_sync_skips_work_when_compact_state_is_unchanged` and `TestConversationsPanel::test_exact_deep_link_rejects_changed_snapshot_before_selection[stale]` also fail alone with origin/dev's `personas_screen.py` and test file, so they are not caused by this change.

Verified on base origin/dev 647f3e6484, Windows private-profile runner:
- Both tests with dev's `personas_screen.py`: 2 failed (header read "Characters — who the AI plays · 0"). With the fix: both pass.
- `test_personas_workbench.py` + `test_roleplay_frame_state.py` + `Tests/Architecture/test_module_size_ratchet.py` (`-n 2`): 691 passed, 1 failed. The failure, `test_resize_sync_skips_work_when_compact_state_is_unchanged`, also fails alone with dev's own files.
- `Tests/lint/ruff_gate.py` (ruff 0.16.6): passed. `scripts/preflight.sh`: all checks pass except the known local "Canvas Mermaid generated assets" (Python 3.12.10 vs 3.12.11).

User Guide: `Docs/User_Guide/roleplay-chat-dictionaries.md` purpose-line bullet.

Follow-up, not changed here: the Personas, Dictionaries and Lore list titles have a failed "(?)" form, but their header counts do not (`_purpose_line_text` passes `len(self._profiles)`, `_dictionary_total` and `len(self._lore_books_cache)`). `test_profile_save_refresh_failure_updates_purpose_line_and_recovery` in `test_personas_workbench.py` even pins "· 0" after a failed profile refresh.
<!-- SECTION:NOTES:END -->
