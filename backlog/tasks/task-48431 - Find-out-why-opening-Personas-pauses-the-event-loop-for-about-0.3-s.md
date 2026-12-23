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

In that CI run the first four gaps measured were 0.05, 0.09, 0.10 and 0.32 s, about 0.55 s together. They fill the 0.59 s between `Initializing PersonasScreen` and `Screen personas mounted` in the job log, and the splash was still showing, so the pause is Personas's own arrival (compose, mount, styling) and not the app's start screen.

The local runs do not show where the time goes. On a developer Mac at load 90-220 the gaps were 6-11 s, but there the test outlasted the 7 s splash, so the app also built and pushed its own start screen (`ChatScreen`) inside the measured window. The stall diagnostics from those runs (`tldw_chatbook.Utils.textual_css_fastpath` `apply` and `_ordered_candidates`, and `screen_registry.load_screen_class` when the test ran alone) may belong to that screen and not to Personas.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The longest gap when Personas opens is measured over several runs on an idle machine or CI runner, with the step it falls in (compose, mount or styling)
- [ ] #2 Either the gap is brought under 0.25 s and the test's limit lowered again, or the notes say why the cost is acceptable
<!-- AC:END -->
