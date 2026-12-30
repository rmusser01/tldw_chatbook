---
id: TASK-51217
title: Keep the user on the chat they switch to during a character activation
status: Done
assignee:
  - '@claude'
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

**Reproduced 2026-12-28** (see the notes). This was first found by reading the code during the review of TASK-49363. It is not caused by TASK-49363: the same code is on `dev`.

Where to look: `activate_character_conversation_after_commit` in `tldw_chatbook/UI/Console_Modules/workspace.py` takes `prior_session_id` at the start. When `_character_conversation_target_visible` is false after the open, `settle_failed_activation` restores that chat without checking what the user has activated since. TASK-49363 fixed the same symptom for ordinary saved-chat opens by telling a rollback apart from the user's own switch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The behaviour is reproduced through the real activation path, or the task is closed with the reason it cannot happen
- [x] #2 A user who switches to another chat during a character activation stays on that chat, and the active workspace matches it
- [x] #3 No failure notice is shown when the only reason the activation did not finish is that the user moved away
- [x] #4 An activation that really fails still returns to the chat that was in front before it
<!-- AC:END -->

## Implementation Plan

1. Reproduce through both real entry points (Roleplay, Console) by pressing another tab in each phase of an activation.
2. Tell the user's own move apart from a failure, using the store's activation epoch and `failed_open_left` (TASK-49363).
3. Leave a superseded activation's chat as an ordinary tab, or do not open it if it is still loading.
4. Make a failed open undo only its own switch.

## Implementation Notes

**Cause.** Both entry points read "the target is not in front" as a failure and went back to the chat they started from. While the chat was still loading, the opener switched to it over the user's choice. From Roleplay the Console was closed too.

**Fix.**
- New result `SUPERSEDED`: the user went to another chat. No failure notice, their chat and workspace stay, the Console stays, and a character chat that had opened stays as an ordinary tab.
- `user_left_character_activation` (`workspace_activation.py`) decides it: the activation epoch moved, no failed open moved it, another chat is in front, and the chat the user started from still existed at the last switch. The last rule keeps two automatic moves from counting: the blank chat a Console makes when it mounts for the first time, and the neighbour that closing a tab uncovers.
- `undo_failed_open`: an open that fails goes back only if the chat in front is the one it started from or put there. This covers ordinary saved chats as well.
- If the open really failed after the user moved, the failure is still reported, the chat is removed, and the user stays where they are.

- A chat that is removed takes its tab off the strip at once (`remove_restored_row`), and pressing a tab whose chat is gone does nothing. Before, that press raised `KeyError` and ended the Console screen.

- A failed open from the Console now shows its notice. The wire to `ChatScreen._notify`, which does not exist, raised `AttributeError` instead; it is gone and the app's own `notify` is used.

**Known limits.** A user who closes the tab they started from, and only then picks another chat, is still taken to the character chat. If a window is open over the Console when an activation from Roleplay is superseded, the Console is not swapped in for Roleplay: it stays on top of it, as before. In the Ctrl+K switcher a superseded open shows as failed with Retry: chats cannot be switched under that window.

**Tests.** The new app tests run with eager tasks, as the real app does and `run_test` does not: a repaint that made a blank chat before the restore was invisible without it. Real tab presses in eight entry and phase combinations; the seven without a failing recheck all failed before the change; failing loads through the real openers; the first Console of an app run, opened from Roleplay in the real app; a trace showed that such a Console makes its blank chat before the activation starts, so the rule for one that appears later is a safeguard with a unit test. `test_character_navigation_screen_reuse.py` could not start on `dev` (it moved the profile after the settings were loaded: `raw_source_selection_changed`); all its tests now use `private_profile_test`.

**Checked.** Five tests in `test_console_roleplay_resume_navigation.py` fail with and without this change (TASK-33001.12).

**Files.** `Chat/console_conversation_activation.py`, `UI/Console_Modules/workspace.py` (size row 9202 -> 9225, fix over a ratchet), `UI/Console_Modules/session.py` (7069 -> 7073, same), `UI/Console_Modules/wiring.py`, `UI/Console_Modules/workspace_activation.py`, `app_destinations.py`, `personas_conversations_controller.py`, `console_session_switcher_modal.py`, `Docs/Architecture/console.md`, `Docs/User_Guide/console/sessions-tabs-workspaces.md`.
