---
id: TASK-68391
title: The vLLM pane replaces a saved profile with default values while it loads
status: In Progress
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
- [ ] #1 A saved profile that arrives while the pane loads is shown and kept unchanged in every field
- [ ] #2 A value a control announces as it mounts does not reset the setup state or drop the connection evidence, also when the pane is rebuilt
- [ ] #3 An edit made as soon as the pane appears is kept
- [ ] #4 Deterministic tests cover this and fail without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add tests on the real Models screen that hold the controls' first values until the profile has loaded; see them fail on dev.
2. Tell a first value from an edit by when it was made: Textual creates the view's `Mount` after its controls have mounted, so their first values are older than it.
3. Use that rule in every handler that reads a control.
4. Revert parts of the fix to check the tests, then run the vLLM UI tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->
