---
id: TASK-50347
title: Clicking Roleplay works right after Resume chat opens a character chat in Console
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 17:25'
labels:
  - console
  - roleplay
  - navigation
  - bug
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
After Resume chat in Roleplay opens a saved character chat in Console, the nav bar still highlights Roleplay and a click on Roleplay does nothing. The user has to go to another screen first. It happens whenever Console was already open and the user left it by clicking the nav bar. Leaving by way of another tab, such as Library, sticks on that tab instead.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After Resume chat opens a character chat, the nav bar highlights Console
- [x] #2 The next click on Roleplay opens Roleplay
- [x] #3 The flow works in the real app
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Make the existing real-app test of this path use the nav bar and see it fail.
2. Re-sync the kept Console's nav bar when the open succeeds, as normal navigation does.
3. Repeat the flow in the real app, with and without the fix.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** A click on the nav bar highlights the clicked destination on the bar of the screen being left. Console is kept between visits, so its own bar still shows the tab clicked to leave it when it comes back, and the bar ignores a click on the destination it thinks is active. Normal navigation corrects this with `_resync_navigation_bar_active` (TASK-34876, CE-007). Resume chat pushes the kept Console itself and never made that call.

**Fix.** `_complete_character_conversation_post_commit` in `tldw_chatbook/app_destinations.py` makes the same call once the chat is open. A failed open needs nothing: it returns to Roleplay, whose own bar was never changed.

**Test.** `test_character_commit_supersedes_queued_home_resume` in `Tests/UI/test_home_console_resume.py` already drove this path in the real app, but reached Roleplay by posting the navigation message, which skips the highlight. It now presses the nav button, checks the highlight after the open and presses Roleplay again. Without the fix it fails on the highlight.

**Checked in the real app** on 2026-12-26, on `dev` at a475cb983f with and without the fix, each on its own scratch profile with one character and one chat. Without the fix, Console was still showing 15 s after the click on Roleplay. With it, Roleplay opened.
<!-- SECTION:NOTES:END -->
