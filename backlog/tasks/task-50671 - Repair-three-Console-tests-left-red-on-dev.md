---
id: TASK-50671
title: Repair three Console tests left red on dev
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 19:10'
updated_date: '2026-12-26 19:10'
labels:
  - console
  - tests
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three Console UI tests fail on dev without any change under test. PRs into dev run only selected tests, so nobody is told. A permanently red test hides the next real failure in the same file.

Two are in `Tests/UI/test_console_run_inspector.py` (row ownership inventory, one bounded body per group). One is in `Tests/UI/test_console_bounded_section.py` (native keyboard scrolling) and fails only sometimes.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 For each test it is recorded whether the test or the app was wrong
- [x] #2 Both run inspector tests pass
- [x] #3 The keyboard scroll test passes on repeated runs, and also when the scroll starts late
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce on current dev and check open PRs for the same repairs
2. Find when each expectation stopped matching the app
3. Repair the wrong side and repeat the timing-dependent test
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All three tests were wrong; no app code changed.

- **Run inspector (2 tests):** commit `3a6f2341e7` added the `Reasoning prefill` row to Selected Conversation on purpose. `UI/Console_Modules/reasoning_prefill.py` produces it and the send summary reads it. The expected list in the test was not updated, and both tests read that list. Added the row.
- **Keyboard scroll:** Textual starts a key's scroll after the next refresh. On a busy machine that is later than the moment `pilot.press` checks for running animations, and `pilot.pause` never waits for them, so the test read the position before or during the movement. The test now waits for each key's exact resting position, which is also stricter than the former "more than" checks.

Checked on dev `183d6a5712`, 2026-12-26: both files pass in full (79 and 53 tests). Delaying only the viewport's deferred `end` scroll by 150 ms made the former test fail (`6 == 35`); the repaired one passed 15 of 15 with the delay and 15 of 15 without it, at a machine load near 70.

Found with these, repaired elsewhere: `test_restore_rehydrates_handoff_draft_once` and `test_durable_resume_starts_with_a_fresh_empty_todo_store` in `Tests/Chat/test_console_chat_store.py` are repaired by PR 4376. PR 4457 carries the same one-line run inspector repair inside a larger batch.
<!-- SECTION:NOTES:END -->
