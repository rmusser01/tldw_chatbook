---
id: TASK-45913
title: Console archive cancellation test calls a removed ChatScreen submit method
status: In Progress
assignee: []
created_date: '2026-12-11 12:23'
labels:
  - follow-up
  - architecture-review-2026-10-25
  - tests
dependencies: []
priority: low
references:
  - Tests/UI/test_console_archive_cancellation.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Found while fixing TASK-43105 (dev 2bb0e6277d, 2026-12-11). `Tests/UI/test_console_archive_cancellation.py:50` calls `ChatScreen._submit_console_native_draft_observed`, which no module under `tldw_chatbook/` defines any more. It is the same drift TASK-43105 fixed in `test_console_terminal_lifetime.py`: the screen's private submit coroutines were removed in 2026-09, and sends now go through the composer. The test cannot exercise archive cancellation as written.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test sends through the composer (or another live public route) and checks the same archive-cancellation behaviour it was written for
- [x] #2 Every node of the file passes, and a negative control shows the test still fails when the cancellation it checks is broken
- [ ] #3 The file runs on a pull-request lane, or the task notes say why not
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`test_cancelled_archive_preflight_restores_only_own_keyboard_draft` now sends through the composer's send action (`_send_console_message_from_visible_action`), using the mounted-console harness from `test_console_blocked_send_recovery.py` (so it is marked `bootstrap_profile`). The old test drove `ChatScreen._submit_console_native_draft_observed`, the `_console_inflight_send_stashes` map and `_console_submit_session_by_task`, none of which exist any more. The archive check (`conversation_send_refusal`) now runs inside the runtime's turn custody (`console_received_dispatch`), before the composer's draft is taken (TASK-33620.15.2 `sent_draft`).

The cancellation the test checks, per owner state (a first send saves the chat, so the check runs; the gate then blocks):
- visible: the turn is stopped with `action_stop_console_run`;
- background: the user switches away, then comes back and stops;
- closed and closed-visible: the tab is closed through `_close_console_session_tab`, the tab's close button route, with its loss confirmation stubbed to accept. Review (the first version called `runtime.close_session` and then ran the draft swap itself) pointed out that this skipped the route's own cleanup and UI sync.

The assertions: the provider is never called for the held send. A stopped chat keeps "unsent draft later" in both the composer and its saved draft. The other tab's draft is never touched. A closed chat is gone, has no shelf entry, and none of its text moves into the remaining tab.

Tab switches go through `_sync_console_session_draft()` (the synchronous draft swap). The first version used `_sync_native_console_chat_ui()`, which can swap later: then the swap ran after the test loaded "other tab draft" and saved it under the wrong chat. That failed 1-2 of 6 nodes per run under load.

Verification on dev d8e6e3b175: 6 passed, three times running, at `-n 4`. Negative control: with `runtime.cancel_received_intents` made a no-op, so Stop no longer cancels the held send, `[visible]` and `[background]` fail ("The stopped turn did not retire"). A gate that ignores cancellation stays green: Stop and close both re-check the turn after the gate (`require_received`) and refuse it. Close-route control (after review, base 82280a724f): making `_close_console_session_tab` put the closed tab's live composer text back after its sync turns `[closed-visible]` red (`'unsent draft later' == ''`). The test as first written would have stayed green, because it ran the swap itself. Dropping the route's `_sync_native_console_chat_ui` call alone stays green: the 0.2 s transcript poll runs the same draft swap.

Also after review: the wait for the send to reach the archive gate went from 10 s to 30 s. Under load ~22 it timed out once in `[closed]` before any close ran. It only bounds a hang. After these changes: 6 passed, five times, serially.

AC#3: the file goes on a PR lane in the lanes PR for this burn-down.
<!-- SECTION:NOTES:END -->
