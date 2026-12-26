---
id: TASK-50747
title: Archived chat can stay in the Conversations rail behind its archive receipt
status: Done
assignee: []
created_date: '2026-12-26 19:15'
updated_date: '2026-12-26 19:15'
labels:
  - console
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After "Archive this chat", the chat is sometimes still listed and selected in the Conversations rail for as long as the "Conversation archived" receipt stays open. The receipt stays until the user acts on it, so the screen contradicts it.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After a saved chat is archived, the Conversations rail stops listing it while the archive receipt is still open, also when the full Console sync that follows is refused.
- [x] #2 Other saved chats stay available in the rail, and Undo lists the chat again, also when the sync is refused.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on unmodified dev in the real app and trace what refreshes the rail.
2. Add a mounted test for the failing order.
3. Refresh the rail directly before the receipt opens.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
`_complete_conversation_archive` now calls `_sync_console_workspace_context()` itself, just before it opens the receipt, and again after Undo. TASK-49889 fixes the same symptom for workspaces, but the cause here differs.

**Cause.** The archive runs inside the Console's own button handler, so the suspend that holds the full sync is handled only after that handler ends. The full sync started after the receipt therefore normally runs, and the rail is right within about a second. But the sync can give up before it reaches the rail, when its presentation read (`prepare_console_presentation_sync`) is refused. Its replay then arrives after the suspend and is held until the receipt closes. The rail depended on that one attempt. Undo depended on it too: once the row really leaves the rail, a refused sync after Undo leaves the restored chat missing (found in review; the test showed it).

**Before, real app on unmodified dev (183d6a5712, scratch profile, load 70-80).** Four archives with a visible receipt: three left the rail 0.5 to 1.3 s after the receipt opened; in the fourth the chat was still listed after 7 s, until Undo closed the receipt. The trace of the fourth shows the full sync ending without a rail refresh, then the suspend, then two held syncs.

**After, real app.** With the same refusal forced during each archive, the chat was gone when the receipt appeared, 3 of 3. In a further run with every sync refused, it stayed gone and Undo brought it back 0.6 s after the receipt closed.

**Test.** `test_archived_chat_leaves_the_rail_while_its_receipt_is_open` presses the real button, refuses the presentation read and checks the mounted rows, including that another saved chat is listed and that Undo brings the archived one back. Each half fails without its line. Two screen doubles gained the new method.

The full sync and its hold under a modal are unchanged. Not covered: Workspaces search results drop archived chats only when they load, so by reading the code a chat archived while such a search is showing stays in those results. That predates this change. The tab strip and transcript behind the receipt still wait for it when it is refused.

Files: `tldw_chatbook/UI/Console_Modules/archive.py` and three files under `Tests/UI/`.
<!-- SECTION:NOTES:END -->
