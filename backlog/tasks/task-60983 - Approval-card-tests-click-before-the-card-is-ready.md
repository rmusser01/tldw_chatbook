---
id: TASK-60983
title: Approval card tests click before the card is ready
status: Done
assignee:
- '@claude'
created_date: '2026-12-31 08:30'
labels:
- tests
- console
priority: medium
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_many_tool_scope_summary_keeps_commit_painted_at_compact_size` fails at random: 14 of 80 runs on `dev` at a load of about 40. A random failure like this turns unrelated PRs red and hides real ones.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is known and written down, including whether users can meet it
- [x] #2 The test passes 80 times in a row under load
- [x] #3 The other tests in the file, and the other tests that check the card's painted buttons, do not depend on the same timing
<!-- AC:END -->

## Implementation Plan

1. Record the card's layout at the failing check and after later pauses, over many runs.
2. Fix the app if Apply is really missing, or the test if it only acts too early.
3. Delay the card's ready step on purpose, to find every test with the same race.

## Implementation Notes

The tests were wrong, not the app. `ChatApprovalCard._defer_decisions` keeps the decision buttons disabled until the card's rows are mounted. The test clicked "More options" after one `pilot.pause()`; when the card was not ready, the click landed on a disabled button and did nothing. The options never opened, Apply was never shown, and the check reported the card in its place. In 160 recorded runs the card was not ready in all 21 that failed and ready in all 139 that passed.

- Tests that act on a freshly filled card now wait with `_wait_for_actionable_card`, in `test_approval_interaction.py`, `test_console_approval_compact_layout.py` and `test_console_approval_ux_journeys.py`.
- The helper now also waits until the buttons' places hold still between two polls. The card can enable its buttons before its first layout, and in a narrow Console it shows three buttons side by side for one layout before it stacks them. Its limit is 30 s instead of 5 s.
- The journeys test's own approval limit is 60 s instead of 10 s, because the wait uses part of it.
- With the ready step delayed by 0.4 s, 16 of 31 tests in the first file and all 4 journeys tests failed before the change.

Checks: the test passes 80 of 80 repeats. The first file passes with the ready step delayed, and with the card's re-layout delayed by 0.25 s (3 tests failed before). `test_approval_action_ownership.py`, `test_permission_review.py` and three more approval files pass with the new helper.

No app code changed. Users can see the unstacked buttons for one layout. A click before the card is ready lands on a button that is drawn as disabled.
