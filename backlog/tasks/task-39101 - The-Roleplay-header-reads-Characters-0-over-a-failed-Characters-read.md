---
id: TASK-39101
title: 'The Roleplay header reads Characters 0 over a failed Characters read'
status: Done
assignee: []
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
- New `TestWorkbenchShell::test_header_purpose_after_a_failed_character_read_claims_no_count` mounts the screen with the real character count read raising `sqlite3.OperationalError`, waits (bounded, `wait_for_condition`) for the failed window, and pins the painted purpose line and the list title.
- `TestServerCharacterSourceIsolation::test_mid_render_invalidation_clears_partial_stale_character_page` pinned `"· 0"` in the header after its failed reload (the defect itself); it now pins the "(?)" line.

Verified on base origin/dev 647f3e6484, Windows private-profile runner:
- Both tests with dev's `personas_screen.py`: 2 failed (header read "Characters — who the AI plays · 0"). With the fix: both pass.
- `test_personas_workbench.py` + `test_roleplay_frame_state.py` + `Tests/Architecture/test_module_size_ratchet.py` (`-n 2`): 691 passed, 1 failed. The failure, `test_resize_sync_skips_work_when_compact_state_is_unchanged`, also fails alone with dev's own files.
- `Tests/lint/ruff_gate.py` (ruff 0.16.6): passed. `scripts/preflight.sh`: all checks pass except the known local "Canvas Mermaid generated assets" (Python 3.12.10 vs 3.12.11).

User Guide: `Docs/User_Guide/roleplay-chat-dictionaries.md` purpose-line bullet.
<!-- SECTION:NOTES:END -->
