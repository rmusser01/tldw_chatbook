---
id: TASK-67829
title: Leaving Models while its vLLM pane loads raises
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 20:50'
updated_date: '2026-12-29 20:50'
labels:
  - bug
  - ui
  - llm-management
  - textual
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
If Lab > Models is left, or the app quits, while the vLLM pane is still being built, the pane raises `NoMatches`. Textual creates no children in a widget that is going away but still sends it `Mount`; the setup view and its three drop-downs then look those children up. TASK-65387 found the same race in the llama.cpp pane and left this pane out. TASK-47106 made the view skip paints during a removal, but not once the app is exiting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving Models while the vLLM pane mounts raises nothing
- [x] #2 An app exit that starts while the vLLM pane mounts raises nothing
- [x] #3 A worker's result that reaches the view after such an exit raises nothing
- [x] #4 Values the pane's own controls announce as it leaves raise nothing
- [x] #5 Deterministic tests cover the view and each of its drop-downs, and fail with any one of the fixes reverted
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add tests that leave the real Models screen, or start the exit, as the view and each drop-down first composes; see them fail on dev.
2. Use the existing `PruneSafeMountMixin` for the view, `PruneSafeSelect` for its drop-downs and `is_retired` in the two methods workers call.
3. Check every worker and deferred callback that reaches the view.
4. Revert each fix alone, then run the vLLM UI tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The same cause as TASK-65387, fixed with the same helpers, all in `UI/LLM_Management/vllm_setup_view.py`:

- **The view:** `PruneSafeMountMixin` drops the `Mount` of a view that is already going away (`#vllm-local-setup`).
- **Its three drop-downs** (profile, returned model, dtype) are now `PruneSafeSelect` (`SelectOverlay`).
- **`apply_state` and `show_profile_validation_error`**, which the screen's workers call, already skipped a removal (TASK-47106). They now use `is_retired`, so they also skip a view that never got children because the app was exiting.
- **The input and dtype handlers:** not in the original report; the new test found one and the review the other. Each control announces its first value as it mounts. If the saved profile arrived by then, the view took that for an edit and painted before all its controls existed (`#vllm-raw-arguments`). Both handlers now ignore these while the view is going away. No edit is lost: a closing view cannot pass one on, and nothing bubbles once the app exits.

The file stays at its 1861-line limit; two blank lines after docstrings made room.

**What the user saw.** An error notice and a log entry. The mount and handler errors come from a widget's own handler, which TASK-32533 keeps from ending the app, and the vLLM workers run with `exit_on_error=False`.

**Checked and left alone.** The view starts no workers. The screen's vLLM workers reach its children only through the two methods above, or through lookups that tolerate a missing child. The delete-profile callback and the path pickers run in a loop that ends before the children leave, and need a view that was fully built.

**Tests.** `Tests/UI/test_vllm_pane_leaves_while_mounting.py` drives the real Models screen, for a removal and an app exit. `TldwCli` already made every `Select` safe during an exit (TASK-41141), so that case checks the view.

**Runs** (macOS, 2026-12-29, each started with the 1-minute load below 40):
- On plain dev the new tests fail with the reported messages. With the fix all 7 pass.
- With one fix reverted at a time, each fails a test: the mixin 2, each drop-down alone 1, `apply_state` 1, `show_profile_validation_error` 1, the input handler 2, the dtype handler 1 (3 runs of 3).
- `test_vllm_lab_workflow.py` (110), the size ratchets, the tests the PR check selects, preflight and the ruff gate pass.
- Also red on dev: two tests in `test_llm_destination_actions.py`, 12 in `test_vllm_lab_geometry.py` (nine at 100x30, three of which stopped at an earlier check there, and three for the delete dialog) and `test_inactive_view_compose_cannot_stall_models_navigation`. "body width 88 did not select vllm-wide" comes and goes on dev as well.
- `test_complete_tab_walk_stays_in_active_vllm_provider[setup_incomplete-size0]` failed once in a long run with the fix, then passed 4 of 4 with it and 6 of 6 on dev. Cause not found.
<!-- SECTION:NOTES:END -->
