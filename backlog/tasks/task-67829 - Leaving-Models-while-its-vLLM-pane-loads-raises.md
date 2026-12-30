---
id: TASK-67829
title: Leaving Models while its vLLM pane loads raises
status: In Progress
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
- [ ] #1 Leaving Models while the vLLM pane mounts raises nothing
- [ ] #2 An app exit that starts while the vLLM pane mounts raises nothing
- [ ] #3 A worker's result that reaches the view after such an exit raises nothing
- [ ] #4 Deterministic tests cover the view and each of its drop-downs, and fail with any one of the fixes reverted
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Add tests that leave the real Models screen, or start the exit, as the view and each drop-down first composes; see them fail on dev.
2. Use the existing `PruneSafeMountMixin` for the view, `PruneSafeSelect` for its drop-downs and `is_retired` in the two methods workers call.
3. Check every worker and deferred callback that reaches the view.
4. Revert each fix alone, then run the vLLM UI tests, the size ratchets and preflight.
<!-- SECTION:PLAN:END -->
