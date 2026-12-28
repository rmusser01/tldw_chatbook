---
id: TASK-51217
title: Keep the user on the chat they switch to during a character activation
status: To Do
assignee: []
created_date: '2026-12-26 17:30'
labels:
  - console
  - bug
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening a saved character chat from Roleplay runs a character activation in the Console. If the user goes to another chat while it is still finishing, the activation appears to treat that as a failure: it finds its own chat is not the one shown, and goes back to the chat that was in front when it started. The user would lose the chat they had just chosen and see "The conversation could not be opened."

**Unreproduced.** This was found by reading the code during the review of TASK-49363 and has not been seen in the running app or in a test. It is not caused by TASK-49363: the same code is on `dev`.

Where to look: `activate_character_conversation_after_commit` in `tldw_chatbook/UI/Console_Modules/workspace.py` takes `prior_session_id` at the start. When `_character_conversation_target_visible` is false after the open, `settle_failed_activation` restores that chat without checking what the user has activated since. TASK-49363 fixed the same symptom for ordinary saved-chat opens by telling a rollback apart from the user's own switch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The behaviour is reproduced through the real activation path, or the task is closed with the reason it cannot happen
- [ ] #2 A user who switches to another chat during a character activation stays on that chat, and the active workspace matches it
- [ ] #3 No failure notice is shown when the only reason the activation did not finish is that the user moved away
- [ ] #4 An activation that really fails still returns to the chat that was in front before it
<!-- AC:END -->
