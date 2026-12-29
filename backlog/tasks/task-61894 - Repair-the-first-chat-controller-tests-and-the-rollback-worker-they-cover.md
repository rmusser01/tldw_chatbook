---
id: TASK-61894
title: Repair the first-chat controller tests and the rollback worker they cover
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 22:25'
labels:
  - console
  - first-run-wizard
  - tests
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
All 12 tests in `Tests/UI/test_console_first_chat_controller.py` fail on dev, and no PR check runs the file. They cover the hand-over from setup to Console after Start chatting: when it may take over a chat, how it undoes itself, and what it logs. Their setup builds the session controller with an argument list that no longer exists, so none of them reaches the code they protect.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All 12 tests pass on a branch from the current dev, and no assertion was dropped or loosened
- [x] #2 The test setup takes its argument list from the controller itself, so a new argument cannot break it again
- [x] #3 A refused worker during a rollback leaves no coroutine behind that never runs
- [x] #4 Each repaired test fails when the behaviour it protects is broken
- [x] #5 The PR checks run the file
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Build the controller through the shared `stub_session_controller`, which reads the argument names from the real signature.
2. Bring the config races in line with TASK-34100.5: only a write that changes the derived defaults stops a hand-over.
3. Look for causes behind the setup error, and repair the app where a test shows a real fault.
4. Break each protected behaviour in a copy and check that a test notices.
5. Add the file to the PR gate census.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The file came to dev on 2026-10-12 (3a6263c8a7) with a controller setup that was already out of date, so it never passed there.

- **Setup:** `_controller()` now uses the shared `stub_session_controller` in `Tests/UI/console_controller_stubs.py`. That helper reads the argument names from the real signature, and every callback a test does not wire raises.
- **Config races:** since TASK-34100.5 an older config generation alone no longer stops a hand-over. The two race tests therefore switch the saved model. The release-and-warn-once test uses a chat that is gone and was not reserved, which still releases. The acknowledgement test stages an older generation, so its successful retry proves the new rule.
- **App fault behind the setup error:** `_resync_mounted_console_after_first_chat_rollback` handed `run_worker` a ready-made coroutine. A refused worker left it behind, never run. It now hands over a `partial`, which Textual runs the same way.
- **Checks added:**
  - The eligibility query may not create a missing store.
  - An undo that fails inside (the app only logs it) is noticed.
  - Both race tests check the reason the user is given. Without that they passed even with the defaults check switched off, because the later acknowledgement guard can never succeed in this setup and undid the hand-over anyway.

**Verified** on dev 084ae8e78a: 12 of 12 pass. With the app line unchanged, the three rollback tests fail. 13 further breaks in a copy each make the matching test fail. Between them, every one of the 12 tests is caught at least once. The first-chat architecture guards pass.

Two tests in `test_console_roleplay_resume_navigation.py` fail with and without this change (TASK-33001.12).

Left out: a check that Console moves to the Default workspace only after a successful retry. That call is part of TASK-57038, which is not on dev yet.
<!-- SECTION:NOTES:END -->
