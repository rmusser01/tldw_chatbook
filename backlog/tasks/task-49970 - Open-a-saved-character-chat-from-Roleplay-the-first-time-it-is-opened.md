---
id: TASK-49970
title: Open a saved character chat from Roleplay the first time it is opened
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 15:20'
labels:
  - console
  - roleplay
  - bug
dependencies: []
priority: high
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resume chat in Roleplay can leave the button on "Finishing…" for good, with the CPU idle and the chat not open. It was first seen on a brand-new profile, and quitting and launching again seemed to cure it. The user cannot open the chat or press the button again without leaving the conversation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved character chat that has never been opened in Console opens from Roleplay on the first try
- [x] #2 A write to another chat while the chat is opening does not undo the open
- [x] #3 A chat or character that is deleted while the chat is opening is still refused
- [x] #4 When an open fails after it reached "Finishing…", the user can open the chat and try again without leaving Roleplay
- [x] #5 The flow works in the real app on the first launch of a new profile
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce in the real app on a scratch profile and find what the open is waiting for.
2. Write tests that fail for that cause: the recheck after opening and the Roleplay button.
3. Fix the recheck and the button, then repeat the live flow on a new profile.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Nothing was being waited on. The chat opened in Console and was then undone.

- Opening a chat whose active leaf was never saved writes `active_leaf_message_id`. Any write to a conversation moves the global search revision.
- After opening, `activate_character_conversation_after_commit` rechecked the whole request, including the revision taken before the open. The open failed on its own write and went back to Roleplay.
- For that result `_resume_in_console` refreshed the conversation list, which closed the chat's preview, but left the preview and its "Finishing…" button on screen with nothing behind them.
- A second try worked because the first one had already saved the leaf. A relaunch is not what cures it, and neither is setup: only a chat with no saved leaf is affected.

**Fix.**

- `UI/Console_Modules/workspace.py`: the recheck after opening passes the target, not the request. It still checks the exact chat, its owner and its character, but no longer the global revision. The check before opening is unchanged.
- `UI/Persona_Modules/personas_conversations_controller.py`: refreshing the list now takes a preview that is on screen down with it. After a failed open the user is returned to the list, with the chat's row focused. This also fixes searching while a chat is open, which left the same dead buttons.
- A failed open leaves the screen alone when the user has moved on to an editor, another chat or another character, does not take focus from an editor or a search box, and no longer paints its state on another chat's button. The message names the chat that failed when its preview is not on screen.
- `UI/Screens/personas_screen.py`: Back to conversations reopens a collapsed Inspector, so the list it returns to can be seen. Opening a chat drops a search that has not started yet, which would otherwise close the chat again; leaving the chat runs it.

**Tests.** All fail without the fix, except the two deletion cases, which guard what must not change.

- `Tests/UI/test_home_console_resume.py`: the existing real-app test of this path seeded a chat with no messages, so there was no leaf to save and it never saw the bug. It now seeds one. A new test has the real Console refuse the chat after it is shown: Roleplay comes back with the list focused, and the second try opens the chat.
- `Tests/Chat/test_console_conversation_activation.py`: the recheck against a real database after the chat's own leaf write, a change to another chat, a deleted chat and a deleted character.
- `Tests/UI/test_personas_workbench.py`: a failed open returns to a visible list from which the chat can be tried again (wide, Inspector collapsed, 52x20); it leaves a new character's editor, an Edit form, the Library search box and another open chat alone; it selects the row again when the user had gone back to the list; a search closes the open preview; opening a chat drops a waiting search, and leaving the chat runs it.

**Checked in the real app** on 2026-12-26, on `dev` at a475cb983f plus this fix, with a new scratch profile holding one character and one chat with no saved leaf. On the first launch the chat opened 5.6 s after Resume chat and was still open 10 s later. A second run on 2054521417, with the changes for failed opens, took 5.3 s. On `dev` at fadf070af2 without the fix, the same steps ended on Roleplay with "Finishing…".
<!-- SECTION:NOTES:END -->
