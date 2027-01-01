---
id: TASK-68391
title: The vLLM pane replaces a saved profile with default values while it loads
status: Done
assignee:
  - '@claude'
created_date: '2026-12-30 17:20'
updated_date: '2026-12-30 17:20'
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
In Lab > Models > vLLM, a saved launch profile can turn into the default values while the pane loads, and "Save changes" would then write those over the profile. The pane's controls announce their first values as they mount, and the pane takes them for the user's edits if the profile has arrived by then. Found while fixing TASK-67829.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved profile that arrives while the pane loads is shown and kept unchanged in every field
- [x] #2 A value a control announces as it mounts does not reset the setup state or drop the connection evidence, also when the pane is rebuilt
- [x] #3 An edit made as soon as the pane appears is kept
- [x] #4 Deterministic tests cover this and fail without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add tests on the real Models screen that hold the controls' first values until the profile has loaded; see them fail on dev.
2. Tell a first value from an edit by when it was made: Textual creates the view's `Mount` after its controls have mounted, so their first values are older than it.
3. Use that rule in every handler that reads a control.
4. Revert parts of the fix to check the tests, then run the vLLM UI tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** The view composes its controls from the default draft. An `Input` or `Select` that starts with a value posts `Changed` for it while mounting, and the view reads that message only once it has mounted itself. If the saved profile was in by then, the handlers took the defaults for edits. On dev this changed the Python environment, bind address, port and dtype, reset the setup state, invalidated the connection (`target_changed`), and even asked the screen to select the default profile.

**Fix**, in `UI/LLM_Management/vllm_setup_view.py`: all five handlers that read a control ignore a change made no later than the view's own `Mount`. Textual creates that event after every control has mounted, so a control's first value is always older and an edit made on the mounted pane always newer. The port no longer needs its own check ("8000" against 8000).

**Why not the Settings pattern** (TASK-38975: ignore a message whose value the field no longer holds). It drops a real edit when the screen repaints the field before the edit is read; a test shows that. It would also have let the port through.

**What each control announces.** Profile drop-down, profile name, Python environment, bind address, port and dtype: their default. The other inputs start blank and the returned-model drop-down starts empty, so they announce nothing; nor does the raw-arguments `TextArea`.

**Limit.** An edit made before the pane has finished mounting is not counted, and the field is repainted with the profile's value. The controls still show placeholders then.

**Tests.** `Tests/UI/test_vllm_pane_mount_values_are_not_edits.py` drives the real Models screen, loads the profile only once the view has a first value to read, and covers the first open, the rebuilt pane and early edits. In `test_vllm_lab_workflow.py` one test forged an event without a time, and the shared helper returned before the pane had mounted; both are corrected.

The file stays at its 1861-line limit; six blank lines after docstrings made room.
<!-- SECTION:NOTES:END -->
