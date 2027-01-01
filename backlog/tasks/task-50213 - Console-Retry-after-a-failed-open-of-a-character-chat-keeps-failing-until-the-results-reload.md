---
id: TASK-50213
title: >-
  Console - Retry after a failed open of a character chat keeps failing until
  the results reload
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:00'
labels:
  - bug
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In the Ctrl+K switcher's Character chats, "Could not open chat" offers **Retry**. That Retry resends the search revision of the page that was loaded before the failure. The revision is global: any write to a chat, message or character moves it, and the check before opening refuses a request with an old one. So once anything has been written since the page loaded, Retry fails again every time it is pressed. The failed open can be that write itself, because opening saves the chat. Only an open interrupted by the quit question reloaded the results first. Found in the review of PR 4493 (TASK-49970), which fixed the same kind of mistake on the Roleplay path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After an open that failed once and wrote to the database, Retry opens the exact chat
- [x] #2 After an open refused because another chat was written, Retry opens the exact chat
- [x] #3 Enter on the same row after a failed open behaves like Retry
- [x] #4 When the reloaded results no longer hold the chat, nothing is opened in its place and a visible notice says so
- [x] #5 A failed open keeps its Retry when the live list of open agents changes
- [x] #6 After a retry fails too, the highlight and Enter stay on the same chat
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce with the mounted Console, its real coordinator and a real database.
2. Send every retry of a failed open through the reload the quit-interrupted retry already uses.
3. Keep a visible failure through the live poll, and keep the retried row as the highlighted one.
4. Keep the refusal of an old revision as it is: it asks for a new page of results on purpose.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Confirmed.** With the mounted Console and a real database, Retry after another chat was written ended in "Could not open chat" again. A failed open moves the revision too (traced 4 to 5), because opening saves the chat.

**Changed**, all in `console_session_switcher_modal.py`:
- Every retry of an open that ended in "Could not open chat" now reloads the results first, then opens the same chat. Before, only a retry after a quit interruption did. It covers Retry, Enter and a click on the same row.
- The reload treats the retried row as the one to keep. If the chat is gone, the existing "no longer available" toast appears; before, only a hidden status line said so. If the retry fails too, the highlight and Enter stay on that chat instead of jumping to the first match.
- A visible failure now survives the 0.2 s poll of open agents. A failed open changes that list, and the poll then reloaded the results and took Retry away.
- A reload that itself failed no longer claims that the chat is gone.
- A second Retry press during the reload is ignored.

The check before opening still refuses an old revision. That is deliberate: it asks for a new page of results.

**Not changed:**
- If the list of open agents changes during the short reload, that reload is dropped and the poll's own reload takes its place. It carries the retry on: the same chat opens once the newer results are there, without another key. Pressing Retry has already taken the failure off the screen, so the rule that holds the poll's reload back while a failure is visible does not apply here. `test_failed_retry_refreshes_only_the_same_live_target[open-agents]` covers this.
- The reload keeps the page. With more than 50 matches, a chat that moved to another page is reported as no longer available.

**Tests:** `test_retry_after_failed_open_uses_the_current_search_revision` (4 cases) and `test_a_second_failure_keeps_the_highlight_on_the_retried_chat` fail with the old modal and pass with the new one. `test_failed_retry_refreshes_only_the_same_live_target` now also covers ordinary failures and a failed reload.

**Files:** the modal, `Tests/UI/test_console_character_activation_presentation.py`, `Docs/User_Guide/console/sessions-tabs-workspaces.md`.
<!-- SECTION:NOTES:END -->
