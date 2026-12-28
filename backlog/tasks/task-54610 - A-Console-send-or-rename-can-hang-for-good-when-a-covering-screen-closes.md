---
id: TASK-54610
title: A Console send or rename can hang for good when a covering screen closes
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28 20:50'
updated_date: '2026-12-28 22:20'
labels:
  - console
  - correctness
priority: high
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A send, and the rename of a saved chat, each wait for the Console's next refresh before they go on. If another screen covers the Console at that moment and closes at once, the wait never ends. The next send or rename waits for the one before it, so one lost wait stops sending, or renaming, until the Console is rebuilt.

The review of TASK-54573 (PR 4565, open when this was written) found both by reading.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 It is shown, with the order forced on dev, whether a send and a rename are lost, and what the user then sees
- [x] #2 A send started as another screen covers the Console goes out exactly once when that screen closes, and the next message can be sent
- [x] #3 A rename started under another screen is confirmed when that screen closes, and the next rename is saved
- [x] #4 "Sending…" is still drawn before the message row, and the row before the send starts
- [x] #5 The existing send and rename tests pass, or are shown to fail the same way on dev
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Force the order on unmodified dev with a covering screen that never runs what is queued on it: once at each wait of a send, once for a rename.
2. Queue these waits on the Console's own screen. A Console that is already closing still sends at once, as before.
3. Run the forced tests, the existing send and rename tests and preflight, check the running app, then a local review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A send and a rename now wait on the Console's own refresh, so no other screen can take the wait with it.

**Cause.** Textual hands a `call_after_refresh` callback to the screen on top. If that screen closes before its next idle, the callback is gone.

**Shown on dev with the order forced.** I did not look for it happening unforced.
- **Send**, at both of its waits: the chat stays on "Sending…" and nothing reaches the model. Later sends get "Not sent: your previous message is still being sent."
- **Rename**: the new title is saved but never confirmed. The next rename is dropped without a message, because the first still holds the rename lock.

**Fix.**
- Both waits of a send (`_mount_row`, `_dispatch_once_laid_out`) and the rename's wait (`wait_for_publication`) are queued on the Console with Textual's private `Screen._invoke_later`, through the Console's own message queue. That queue refuses once the Console is closing, so the callers' fallbacks still work.
- Not a mixin on the whole Console screen: some of its `call_after_refresh` calls wait for a dialog on top on purpose.
- The message row's wait used to pass through the status line, which kept it behind the "Sending…" frame. Without that, ordinary sends waited 1 to 3 extra frame timers (24 of 28 sends; 2 of 28 on dev). One `asyncio.sleep(0)` restores it: 0 of 14.

**Tests.** `test_console_covered_send_and_rename.py` forces the loss at each wait, under a full screen and under a dialog, then sends or renames once more. All 6 cases fail on dev. `test_title_receipt_retires_when_the_tray_is_replaced` held the old callback; it now holds the new one and records which message queue delivered it. The other send and rename test files pass.

**In the running app** (scratch profile, fake model): messages sent with the command palette or Settings opened straight after Enter each went out once, and two renames in a row were confirmed.

**Not done here.** Two more places have the same shape, seen by reading only:
- The Console terminal's `_frame_pending` (`terminal.py`): a lost callback would stop the terminal from being redrawn.
- Putting back the "New conversation" control after a rail rebuild (`_on_console_workspace_context_recomposed` in `chat_screen.py`): the control would be missing until the next rebuild.

**Files:** `UI/Console_Modules/send_acknowledgement.py`, `Widgets/Console/console_workspace_context.py`, two test files.
<!-- SECTION:NOTES:END -->
