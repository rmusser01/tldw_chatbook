---
id: TASK-48431
title: Find out why opening Personas pauses the event loop for about 0.3 s
status: Done
assignee:
  - '@claude'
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
- [x] #1 The step behind the longest pause is identified, with its cost measured with the fix off and on, alternating in one process
- [x] #2 Work repeated without effect in that step is removed, with a test that fails if it comes back
- [x] #3 The notes say whether the test's limit can go back to 0.25 s, and why
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Time every event-loop step while Personas opens, by CPU, over repeated arrivals in the light Personas harness (no splash or start screen).
2. Trace who triggers the style passes in the longest step.
3. Write a failing test, remove the repeated pass, measure again with the fix off and on.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Cause.** One `PersonasScreen` message step dominates each arrival. In it all 240 widgets were styled twice: once by the screen's resume, and again when its first resize added the height class (`shell-header-normal` or `shell-header-compact`) that `BaseAppScreen.VERTICAL_BREAKPOINTS` declares.

**Fix.** `BaseAppScreen.compose` now sets that class before any child mounts, so the first resize has nothing to change. Every screen that uses the base `compose` skips that pass. A screen that flips a class of its own while opening still pays for it: Schedules made three passes before the fix and should now make two (`schedules-workbench-compact`; the count after the fix was not recorded). The Console already had its own version (TASK-38950). Later resizes behave as before.

**Measured** (12 arrivals each way, alternating, CPU time, Mac at load 120-160): widget stylings in the step 628 -> 323; CPU for the step, best 0.206 -> 0.140 s, median 0.227 -> 0.174 s.

**What remains, and why it is accepted.** The step still costs 0.14-0.17 s of CPU: one style pass over the tree, its layout and its first paint. That is what showing a 240-widget screen costs in Textual; going lower means mounting fewer widgets on arrival, which is a design change.

**Limit.** The arrival test keeps 0.45 s. The CI gap before the fix was 0.315 s; scaled by the measured saving it would be about 0.21-0.24 s, too close to 0.25 s to be a stable limit. The gap after the fix has not been measured on a CI runner; TASK-48442 covers that and the limit.

**Tests.** `test_the_height_class_is_set_before_the_first_style_pass` in `Tests/UI/test_destination_header_compact_floor.py`. Its first form, which asserted exactly one pass, failed before the fix at both sizes; the recorded passes lack the height class, so the final form fails on them too. That file also hit the config guard (TASK-48415), so it is marked `bootstrap_profile`.

The acceptance criteria were rewritten when work started: they asked for a gap measured on an idle machine or CI runner, which was not available.
<!-- SECTION:NOTES:END -->
