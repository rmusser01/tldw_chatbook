---
id: TASK-47884
title: Name tabs by title in the quit dialog
status: Done
created_date: 2026-12-19 21:24
labels:
- console
- ux
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found in the 2026-12-19 live Console UX walkthrough (building a Pac-Man game into a folder with a local llama.cpp reasoning model; critique snapshot .impeccable/critique/2026-12-19T19-31-14Z__tldw-chatbook-ui-screens-chat-screen-py.md). The quit dialog listed 'Affected tabs: "Tab 1"' with a note that tab numbers follow the strip, while the strip shows titles. Trace and record the cause (file:line) before changing behaviour.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The quit dialog names affected tabs by their visible titles
- [x] #2 Regression test pins it
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace where the quit dialog gets its tab labels, and check for a governing decision.
2. If the labels are positional by decision, send the finding back for an owner ruling rather than reversing a recorded privacy rule here (precedent: lessons-testing-evidence "A finding filed as 'the product contradicts the ADR'...", TASK-47519).
3. (2026-12-20, owner chose option (a)) Amend ADR-098 for the rendered dialog text only. Keep the close and quit projections content-free, and look up the strip title when the text is rendered. Write tests first: the dialogs show the strip title, literal markup, newline and long titles are safe, and no log line carries the title. Update the tests that pin "Tab N", and the User Guide.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Owner decision (2026-12-20, relayed by the coordinator): option (a). The close dialog, its failure notice and the quit dialog name tabs by their visible tab-strip title. ADR-098's loss-dialog section has a dated amendment. It reverses the 2026-10-31 "Tab N" rule for the rendered text only and keeps everything else.

Cause (traced on base 64e6b4b137, kept for the record): `loss_inventory.py` `console_quit_impact` labelled each affected tab with `tab_display_title` ("Tab N"). `quit_dialog_message` printed that label plus `TAB_NUMBER_NOTE`. The close dialog and toasts took the same label through `session.py` `_session_close_display_title`. This was deliberate (ADR-098, TASK-33628.17).

Where titles flow. The projection (`ConsoleQuitImpact.tabs`, `ConsoleSessionCloseImpact`) is used for the dialog text and for the quit flow's revision re-check (`console_quit_impact(runtime) == impact`). It is not logged or exported. The close label reaches only the dialog title and the `notify(..., markup=False)` toasts. `_report_session_close_failure` logs stage, error type and origin, never the title. The projection therefore stays content-free ("Tab N" labels, session ids), and the title is looked up only when text is rendered.

Changes:
- `loss_inventory.py`: new `tab_title_label(title)` returns the strip's own `ConsoleSessionSurface._display_title`: one sanitized line, controls shown as "?", newlines collapsed, cut to 19 cells with an ellipsis. A blank title reads "Untitled chat". New `visible_tab_titles(store)` maps session id to that label and never raises. `quit_dialog_message(impact, store=None)` names each tab from it, falling back to "Tab N". `TAB_NUMBER_NOTE` is removed from both dialogs.
- `session.py` `_session_close_display_title`: the strip title, or "Tab" once the tab is gone.
- `app_lifecycle.py`: passes the runtime's store to `quit_dialog_message`, a one-line change with no net growth (the file sits at its 2,174 budget).
- Dialogs already render title and message with `markup=False` (`confirmation_dialog.py:142-143`), and toasts pass `markup=False`. No tooltip interpolates a title here.

Tests (written first; the UI test failed on the old sources with 'Affected tabs: "Tab 1"'):
- `Tests/UI/test_console_session_close_impact.py::test_close_and_quit_name_a_tab_by_its_strip_title[*]`: blank, plain, `[bold]` markup, `[b]x[/]` with a newline, an ESC/BEL control title, and an 80-char title. The close label and the quit line both show the strip's label.
- `...::test_loss_projection_stays_content_free_and_titles_are_added_when_rendered`: `repr(impact)` and the store-less message carry no title, and the rendered message does.
- `Tests/UI/test_console_quit_loss_guard.py::test_close_and_quit_show_the_strip_title_literally_and_never_log_it` (real app, 235x52, PR-gate census): renames the tab to `[b]Quarterly[/] plan\nsecond line xxx…`. Both dialogs paint the strip label `[b]Quarterly[/] pl…` literally. A loguru sink attached after start-up, with a probe line proving it stayed attached, sees neither the raw nor the shown title.
- Updated deliberately: `test_app_quit_guard.py` ("Chat 1"); `test_console_quit_loss_guard.py` (Temporary-tab tests now expect the prompt-derived or renamed title; the Home test was renamed and its census row updated); `test_console_session_tab_close.py` (12 "Tab 2" pins now expect the strip title, via a `_strip_title` helper); `test_console_command_rows_not_loss.py` (two tabs can share one strip title, "Reply with exactly…", so the check that the saved tab is not listed now reads the content-free projection's session ids).

Verification (2026-12-20, branch fix/console-ux-E-chrome on ee572770f1 plus this change): affected files (close-impact, quit guards, tab close, command rows, size ratchet, ordinary-tree widening) 300 passed, 6 failed. Of the 6, 3 were test-side fixes, now green in an 18-passed re-run of the two files they belong to. Two are size-ratchet rows for files the branch does not touch (llm_screen.py and Model_Artifacts/service.py), which are base reds. The last, the close dialog's Stay not yet mounted under load in the command-rows draft test, passed unchanged in the re-run. Strip-fit files: 25 passed, 5 failed, and the same 5 fail on the pre-change sources (4 RecoveryRequired, 1 empty tab render). Size ratchets serial: only those two untouched rows fail; chat_screen.py is 24669 against 24678 on base. ruff F, ruff_gate, markup check and preflight all OK.

Docs: `Docs/User_Guide/console/sessions-tabs-workspaces.md` (close and quit paragraphs).

Option (b) (ordinals in the strip) was started and then dropped when the owner chose (a); none of it was kept.
Review fix (2026-12-20, Minor 7): every Temporary tab is titled "Temporary", so the quit list could read `"Temporary", "Temporary"`. When listed titles collide, each one adds its position from the content-free projection label: `"Temporary" (tab 1), "Plan", "Temporary" (tab 3)` (`loss_inventory.quit_dialog_message`). Test: `Tests/UI/test_console_session_close_impact.py::test_quit_list_tells_tabs_with_the_same_title_apart_by_position`. The ADR amendment and the User Guide close/quit paragraph say so.
Review-fix verification (2026-12-20, fix/console-ux-E-chrome on 3999c0b001 plus these fixes): 80 affected test files at `-n 3` gave 3,567 passed, 31 failed and 1 skipped. Of the 31: 22 are `test_console_parallel_runs` RecoveryRequired (no bootstrap marker, also red on base); 1 is the admitted-root census, whose remaining rows are in files the branch does not touch; 6 also fail on the pre-change sources (wrong_file_hazard x3, workspace_file_roots x2, probe_17500); 2 were load flakes that pass alone (workflow_task_scope, buddy). Size ratchets, serial: only the base rows for llm_screen.py and Model_Artifacts/service.py fail. ruff F, ruff_gate, the markup check and preflight pass.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
