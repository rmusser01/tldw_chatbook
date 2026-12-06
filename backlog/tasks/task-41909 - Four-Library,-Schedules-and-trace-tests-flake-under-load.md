---
id: TASK-41909
title: "Four Library, Schedules and trace tests flake under load"
status: To Do
assignee: []
created_date: 2026-11-18 20:31
updated_date: 2026-11-18 20:31
labels:
- follow-up
- tests
priority: low
references:
- Tests/UI/test_library_media_render_fixes.py
- Tests/UI/test_library_rail_switch_keeps_reader_and_note.py
- Tests/UI/test_schedules_workbench.py
- Tests/Chat/test_console_trace_maintenance_parking.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen in round-16 runs, unchanged by round 16: `test_more_reads_as_an_open_disclosure_while_it_is_open` ("More ▴" still painted after close), `test_programmatic_media_row_restore_keeps_reader_until_user_keys` (about 10-15% under load, Media owners not settling), the Schedules definition Runs-on nodes (`test_definition_runs_on_retry_button_rebegins_a_failed_transfer` and siblings, about 1 in 3-5), and `test_a_signal_woken_real_pass_opens_only_its_write_transaction` (once in a serial recovered-suites run).

TASK-43527 (2026-11-30): one failure of `test_programmatic_media_row_restore_keeps_reader_until_user_keys` was traced, on dev 3fd4756b9f plus that task's change, with twelve busy loops and eight test processes on the machine. That task's change did not run in it: every entry attempt saw the page already loaded. At the 30 s timeout every owner had retired except `_library_notes_programmatic_focus_target`, which still pointed at the attached `#library-media-row-0`. The two entry attempts after the canvas repaint (`_re_request_armed_list_entry_focus`, then `focus_pending_entry`) had each marked row 0 in `LibraryScreen._focus_library_list_entry` and called `set_focus` on it before it was focusable, so neither landed and no focus event came to consume the mark. The entry window closed 2 ms later (3.2 s after the arm under that load), which ended the retries. `_restore_library_media_focus` releases its mark when its write does not land; the entry path does not. TASK-43527 did not change that. (The guard dev gained on 2026-11-30, 1656854919, stops the entry marking a row that already holds focus; this is the other case, a write that does not land.) At ordinary load the timeout did not show on either tree there (0 of 16 without that change, 0 of 8 with it, eight processes at once; 12 of 12 each side at `-n 4`). It also failed in 2 of 2 serial runs of the whole rail-switch file with that change while other sessions held the machine at 45 to 71 % load; those two runs were not traced, and a third at 36 to 71 % passed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Each flake's cause is named, as timing or as a defect
- [ ] #2 Each passes 10 of 10 at `-n 4` with the load recorded, or its defect is fixed with a red-before test
<!-- AC:END -->
