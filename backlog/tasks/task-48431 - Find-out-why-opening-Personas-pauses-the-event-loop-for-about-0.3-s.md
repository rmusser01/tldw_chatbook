---
id: TASK-48431
title: Find out why opening Personas pauses the event loop for about 0.3 s
status: To Do
assignee: []
created_date: '2026-12-23 19:39'
labels:
  - personas
  - performance
  - tests
dependencies:
  - TASK-48415
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening Personas paused the event loop for 0.315 s on a Linux CI runner on 2026-12-23 (one run of `test_inactive_editor_compose_cannot_stall_personas_navigation` in `Tests/UI/test_personas_deferred_center_views.py`, PR 4359). The test's limit was 0.25 s. TASK-48415 raised it to 0.45 s, because the test is about an unopened editor blocking arrival and that did not happen. A pause between 0.25 s and 0.45 s from opening the screen no longer fails it, so this task looks at that cost.

On a developer Mac at load 90-220 the gaps were 6-11 s. In the whole-file runs there the app's own stall diagnostics name only styling: `tldw_chatbook.Utils.textual_css_fastpath`, `apply` and `_ordered_candidates`. When the test runs on its own they name importing the app's start screen (`screen_registry.load_screen_class`), which is not Personas.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The longest gap when Personas opens is measured over several runs on an idle machine or CI runner, split into start-up import and styling cost
- [ ] #2 Either the gap is brought under 0.25 s and the test's limit lowered again, or the notes say why the cost is acceptable
<!-- AC:END -->
