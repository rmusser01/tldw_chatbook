---
id: TASK-50613
title: Roleplay keeps the selected character after Resume chat
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 18:45'
labels:
  - roleplay
  - console
  - navigation
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
In Roleplay, a user selects a character and presses Resume chat on one of its saved chats. On going back to Roleplay, the character is no longer selected: the screen shows the selection from the last normal tab change, or the first row of the list. Leaving Roleplay by any other route keeps the selection, so Resume chat should too.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After Resume chat opens a chat in Console, going back to Roleplay shows the character that was selected
- [x] #2 An open that fails and is rolled back returns to the same live Roleplay screen with its selection
- [x] #3 The selection survives in the real app
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the loss with a real-app test that also covers a rolled-back open.
2. Move the snapshot save out of normal navigation into one method and call it from both paths.
3. Repeat the flow in the real app on a scratch profile.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** Roleplay is built anew on each visit and gets its selection from the snapshot saved when it was left. `_complete_screen_navigation` made that save. Resume chat does not go through it: it pushes Console and removes the Roleplay screen itself, so nothing was saved.

**Fix.** The save is now `NavigationMixin._save_outgoing_screen_snapshot` in `tldw_chatbook/app_navigation.py`. Normal navigation calls it as before. `_complete_character_conversation_post_commit` in `tldw_chatbook/app_destinations.py` calls it once the chat is proved open, just before the Roleplay screen is removed, and only while Roleplay is still the screen under Console. The test-chat preview is kept as well, since it is in the same snapshot. The method uses early returns so that the file stays within its size limit.

**Unsaved flag.** The snapshot holds no editor draft, but it did hold `has_unsaved_changes`. An edit begun while the chat was opening would have come back as "unsaved" with nothing to save, so `PersonasScreen.save_state` no longer saves the flag. The draft itself is still lost on a successful open, as before.

**Rollback.** An open that fails earlier saves nothing. If removing the Roleplay screen itself fails, the snapshot stays in the store, but the live screen returns and its next departure overwrites it.

**Test.** `test_roleplay_selection_survives_resume_chat` in `Tests/UI/test_home_console_resume.py` boots the real app, rolls one open back, lets the next succeed and returns to Roleplay. Without the fix the last step finds the first row selected. It also checks that leaving Console still counts as a departure, which no test did.

**Other test files.** CI runs every test file a PR changes, and `Tests/UI/test_library_inspection_admission.py` was already red on `dev` (1 failed, 43 errors). It had three separate causes, fixed here:
- It builds the real app but lacked the `bootstrap_profile` marker, so every fixture stopped with `raw_source_selection_changed`.
- Its hand-built app copied navigation methods one by one and had fallen behind `_run_admitted_screen_navigation` and `_LEGACY_ROUTE_LIBRARY_NAV_CONTEXT`. It now inherits `NavigationMixin`, so new methods come with it.
- A 2 s wait for a real database read expired on a loaded machine. The four waits on a single read are now 30 s hang guards.

PR 4498 (TASK-49281) lists the first two as known failures and only adds a wait to the same file. The two branches merge without a conflict.

Two rollback tests in `Tests/UI/test_personas_workbench.py` (`promotion_fault`, `named_post_commit_cancellation`) fail the same way with and without the fix.

**Diagnostic inventory.** Regenerated for `app_navigation.py`: one debug line now fits on a single line, with the same text and argument.

**Checked in the real app** on 2026-12-26, on `dev` at 183d6a5712 with the fix, on a scratch profile: select the last character, Resume chat, Home, Roleplay. The character was selected, with its card and chats loaded. The return went through Home because the nav bar ignores a direct click on Roleplay until PR 4503 lands.
<!-- SECTION:NOTES:END -->
