---
id: TASK-48431
title: Find out why opening Personas stalls the event loop past its 0.25 s test limit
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
`test_inactive_editor_compose_cannot_stall_personas_navigation` in `Tests/UI/test_personas_deferred_center_views.py` opens Personas and requires every event-loop gap to stay under 0.25 s. The config guard stopped it before that assertion until TASK-48415. Since then it has failed in every run on a developer Mac at load 90-220.

It is not known whether users feel this stall. Wall-clock gaps were 6-11 s, mostly load. One run timed with the main thread's CPU clock still had a 0.83 s gap, but that run executed the test on its own, so the gap probably came from the app importing its own start screen (`screen_registry.load_screen_class`), not from Personas.

The slow editor body in the test is not mounted, so the cost is elsewhere. In the whole-file runs, which is how CI runs it, the app's own stall diagnostics name only styling: `tldw_chatbook.Utils.textual_css_fastpath`, `apply` and `_ordered_candidates`.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The longest gap when Personas opens is measured on an idle machine or CI runner, split into start-up import and styling cost
- [ ] #2 The test passes there because the stall is fixed, or its limit is changed with that measurement as the reason
<!-- AC:END -->
