---
id: TASK-48909
title: Fix Console rail tests that a late Console refresh can break
status: Done
assignee:
  - '@claude'
created_date: '2026-12-24 20:30'
labels:
  - tests
  - console
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`test_production_workspace_pointer_keeps_pressed_key_across_outer_reflow` failed once in the PR Fast Lane (admission-sensitive 4) on a PR that does not touch the Console rail: the workspace tree had nothing to scroll (`assert tree.max_scroll_y > 0`, 0). A test that fails at random blocks unrelated PRs, and it hides whether the pressed row really survives the reflow.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause is shown by forcing it, and the pointer test fails before and passes after under that condition
- [x] #2 Sibling tests in the file that a late Console refresh can break are fixed and shown the same way
- [x] #3 No assertion is removed, no sleep is added and no limit is raised
- [x] #4 It is recorded whether a user can hit the failure
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace every push into the rail and force one real Console refresh right after the test's own push.
2. Run every live-Console test in the file with a real refresh at every pause, to find siblings.
3. Reuse the helpers from TASK-42148 and TASK-42475 to own the state or wait for a quiet Console.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
A test race, fixed in the test file only.

**Cause.** The pointer test pushes eight hand-built workspaces into a live Console. Any later Console sync (`ChatScreen._sync_console_workspace_context`) publishes what the screen's own builder returns, which in a test profile is an empty tree. That empties the tree and `max_scroll_y` becomes 0. Forced with one real sync queued right after the test's push: the same assertion fails with the same `0 > 0`, and the trace shows the app's push (0 workspaces) 13 ms after the test's (8). That sync landed before the tree was laid out, so the message also shows `classes='h-0'`, which CI's does not. A sync fired after the tree was laid out (13 rows high, `max_scroll_y` 27, 8 workspaces) gives the CI line exactly, so an unfinished layout was not the cause. Which Console sync landed in the CI run is not known; the log does not record it.

**Users cannot hit it.** Outside tests the tree only shows what that builder returns, so a late sync publishes the same workspaces again. With the builder returning the test's state, the pressed row survives a real sync at every pause of the gesture.

**Fixes.**
- Pointer test: the screen's builder publishes the test's state (`_hold_workspace_state`, TASK-42148), for the first push and for the replacement tree near the end. Waiting for a quiet Console is not enough, because the workspace-files refresh can start on any later state build.
- `test_empty_workspace_tree_press_does_not_request_early_reveal`: same hold. It passed even with its row gone, so it now also asserts the row is there.
- `test_mounted_context_activation_never_persists_but_toggle_writes_once`: it checks that an idle pause runs no reconcile, but a sync still in flight requests one. It now waits for a quiet Console and an idle rail before each check. The test counts reconciles, so holding the state would not help. A sync that starts between that wait and the check can still add one; the window is a few pauses, not zero. For the same reason this test cannot pass with a sync at every pause, so it was forced with a worker in flight instead.

**Evidence** (macOS, load 90-140, scratch profile, on dev 7c141bbab4).
- Pointer test: fails before and passes after, both with one late sync and with a sync at every pause. Without the second hold it fails with `KeyError: 'replacement-15'`.
- Empty-press test, sync at every pause: passes; without the hold the new assertion fails with `() == ('workspace-1',)`.
- Mounted-activation test, a Console worker in flight as each rail wait returns: `4 == 3` before, passes after.
- The other live-Console tests in the file pass with a sync at every pause.
- Whole file, nothing forced: 55 passed.

The forcing probe was a throwaway pytest plugin and is not committed.
<!-- SECTION:NOTES:END -->
