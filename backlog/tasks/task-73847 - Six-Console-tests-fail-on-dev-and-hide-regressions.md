---
id: TASK-73847
title: Six Console tests fail on dev and hide regressions
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 23:55'
labels:
  - tests
  - console
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Six Console tests fail on a clean copy of dev. While they are red they protect nothing: the worker-group guard was already red when a dispatch with the wrong group was written for TASK-72960, and only a reviewer noticed. The tests cover dispatch recovery between two reads, a stale Canvas repair, the worker groups that keep a repaint from cancelling a reply, and summaries after a rewind.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 test_repair_rereads_owner_after_read_pass passes, and fails when the second pass trusts what the first one read
- [x] #2 The three cases of test_late_canvas_compile_refusal_cannot_replace_stale_draft pass, and each fails when the check it covers is removed
- [x] #3 test_console_run_and_sync_workers_use_disjoint_groups sees both summarize dispatches, and fails when one of them leaves the run group or when anything but a run coroutine joins it, however that dispatch is spelled; no name is removed from its set
- [x] #4 test_console_rewind_restore_edit_summarize_resume_leak_rule passes, and fails when a summary reaches a point before its anchor
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each failure on a clean copy of dev and find when the app and the test parted.
2. Repair the test, or the app where the test is right.
3. Break the guarded behaviour in a scratch copy and confirm that each repaired test fails.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Only tests change. On a clean copy of dev (7b4ece594f, 2026-12-30) all six fail with the reported errors; in each case the app had moved on and the test had not.

- **Dispatch recovery**: `_reconcile_pass` gained `_read_budget` on 2026-12-07 and the stand-in did not accept it. The stand-in now passes extra keywords through. The test also asserts the reason, `invalid_checkpoint_owner`, because a database, value or runtime error inside the reconcile gives QUARANTINED as well.
- **Canvas repair (3 cases)**: an import used to count as temporary while a chat was unsaved; since the scope carries `ephemeral` only a temporary chat does. The plain session of the test therefore took the saved-chat path, which needs a database. The test now uses a temporary chat, the only kind with a session owner to replace.
- **Worker groups**: the scan now follows a coroutine chosen through a local variable, so both summarize branches are seen. The old scan also saw only 1 of the 28 repaint dispatches it now resolves. Because a repaint can be spelled in more ways than a scan can follow, the guard also asks from the other side: wherever the run group is named (an f-string or literal that starts with `console-run-`), only a run coroutine may be dispatched.
- **Rewind and summarize**: since #2204 a summary is a memory stored for its branch, made through `prepare_chat_request` and `complete_auxiliary`, and refused when it would not shrink the chat. The test still had a gateway without either call, texts too short to summarize, and assertions on the old one-summary-per-chat field and on a function that no longer exists. Those steps now read the stored memory, and the leak rule is checked on a real send from the earlier point.

Evidence, each on a scratch copy of the app with one behaviour broken: a second pass that reuses the rows of the first; the stale-repair check removed as a whole, and its owner, enabled and source parts one at a time; 13 wrong dispatches for the worker groups (source check), one of them also under pytest; branch checks removed from the memory selection; the memory not applied to a send. The matching test failed each time.

Found on the way, not fixed here: in a saved chat, opening an HTML block that Canvas refuses raises `CanvasServiceError`, which the message action does not catch (it catches `CanvasCompileError`), so no repair request is offered. Also, `console-rewind-undo-sync` is missing from `_GROUPS` in `UI/Console_Modules/view_workers.py`, the list of workers captured at quit; no visible effect was confirmed.

Changed: `Tests/Chat/test_console_dispatch_cursor_recovery.py`, `Tests/UI/test_console_message_controller.py`, `Tests/UI/test_chat_screen_worker_groups.py`, `Tests/integration/test_console_rewind_e2e.py`.
<!-- SECTION:NOTES:END -->
