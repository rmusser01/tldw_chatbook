---
id: TASK-65387
title: Leaving Models while its llama.cpp pane loads can end the app
status: Done
assignee:
  - '@claude'
created_date: '2026-12-29 17:55'
updated_date: '2026-12-29 17:55'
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
If Lab > Models is left, or the app quits, while the llama.cpp pane is still being built, the pane can raise `NoMatches`. Textual creates no children in a widget that is going away but still sends it `Mount`; the snapshot manager and the pane's drop-downs then look those children up. In the shipped app such a mount error shows an error notice (TASK-32533), but the runtime install panel's worker makes the same mistake, and a worker's error ends the app. Two tests in `Tests/UI/test_audio_cpp_model_library_handoff.py` fail this way (`#snapshot-slots` and `SelectOverlay`). Found on 2026-12-29 while testing PR 4631. TASK-45983 covers the manager's paints during a removal, but not its own mount.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Leaving Models while the llama.cpp pane mounts raises nothing
- [x] #2 An app exit that starts while the llama.cpp pane mounts raises nothing
- [x] #3 A deterministic test covers the snapshot manager and every drop-down in the pane, and fails without the fix for each cause
- [x] #4 Releases or a registry error that arrive as the pane leaves raise nothing, each with a test that fails without the fix
- [x] #5 The two named tests in `test_audio_cpp_model_library_handoff.py` pass in repeated runs
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce both failures on plain dev.
2. Add a test that leaves the real Models screen, or starts the exit, as the manager and each drop-down first composes; see it fail on dev.
3. Use the existing `PruneSafeMountMixin` (TASK-48551) for the manager and `PruneSafeSelect` (TASK-1960) for the pane's drop-downs.
4. Repeat the two named tests, then run the llama.cpp UI tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
One cause behind both failures, and a user can reach it: leaving Lab while the llama.cpp pane mounts. The fix is in the widgets, with helpers the repo already had.

- **Snapshot manager:** `PruneSafeMountMixin` drops the `Mount` of a manager that is already going away (`#snapshot-slots`).
- **Drop-downs:** all 14 in the pane, and the two the llamafile pane shares, are now `PruneSafeSelect` (`SelectOverlay`).
- **Install panel:** its worker filled a drop-down that was never mounted. Its check after the wait was `is_attached`, which stays true during a removal; it is now `is_retired`. Found by the new test.
- **Runtime controls:** a registry error that arrived during a removal raised from inside an `except` block, past the `except QueryError` beside it. The same check now stops it, also in the once-a-second registry check. Found in review.

**What the user saw.** In the real app on dev 0dd8cc6063, with the widget held until a real click on Home removed the screen, the install panel's error ended the app with a traceback. The manager's error was logged as `unhandled_exception` and the app went on (TASK-32533 keeps it alive). With the fix neither happens.

**Tests.** `Tests/UI/test_llamacpp_pane_leaves_while_mounting.py` leaves the real Models screen as the manager and each drop-down first composes, starts an exit as the manager composes, and holds both workers' reads until the pane is going away. All of it fails on dev. With one fix reverted at a time: mixin 2 red, drop-downs 2 red, install panel 3 red, runtime controls 2 red.

**Runs** (macOS, 2026-12-29, 1-minute load just under 40 at each start):
- Each named test failed on dev with the reported message and passed 4 of 4 with the fix.
- The new file passed 3 of 3 in its final form.
- The llama.cpp, GGUF source, deferred view and Lab adoption files, the module size ratchet and preflight pass, except four tests. Three also fail on plain dev: `test_inactive_view_compose_cannot_stall_models_navigation` (a 0.25 s stall limit), `test_no_timer_path_update_defaults_to_layout_true` (`chat_approval_card.py`) and `test_inventory_started_before_launch_cannot_overwrite_fenced_state` (a 3 s wait that runs out during a slow mount). `test_f9_snapshot_controls_paint_and_keyboard_save[size1]` failed once with the fix and then passed, in both trees.

The vLLM pane has the same bug and is not fixed here: a probe of the same kind failed 3 of 3 on dev.
<!-- SECTION:NOTES:END -->
