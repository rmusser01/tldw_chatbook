---
id: TASK-55037
title: >-
  Hide the application on every route and fail if anything spins; fix the
  Console right rail's loop
status: Done
assignee:
  - '@claude'
created_date: '2026-12-28T19:38:00Z'
labels:
  - console
  - performance
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ADR-385 lets a terminal shell hide the application behind held updates. Rule 3 asks for a check that hides every route for 10 s and fails if a loop runs, and rule 6 makes that a gate before the shell is offered. TASK-47241 fixed the one loop then known, in Console's bounded sections, but the check was never built. Reading for it found the same loop one level up: Console's right rail asks to run again after every refresh for as long as one of its sections is scheduled, and a section that waits for a layout now stays scheduled until one comes. In today's application, with no hold, ordinary content changes behind covering screens caused bursts of passes and no confirmed endless loop, so no user-visible fault is claimed.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A check hides the real application on every registered route for 10 s, entering each route before its first layout and resizing it while hidden, and fails when one callback of one widget repeats without end
- [x] #2 The check is shown to catch a loop: it fails on the right rail before its fix and on the bounded section with TASK-47241's fix undone
- [x] #3 While updates are held, Console's right rail runs at most a few passes, however long a section waits and at whichever height its fold hint changes, and settles after the next layout; a rail removed meanwhile leaves no subscription behind
- [x] #4 With updates flowing, the rail's scheduling is unchanged and the existing rail and bounded-section tests show no new failures against unchanged code
- [x] #5 Every other callback found to ask for itself again after refresh is listed with whether it is limited
- [x] #6 The pull request reports passes and CPU before and after, the check's cost, and what was not verified
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the right rail while held, behind a dialog and behind an opaque screen.
2. Build the check on the real application over every registered route: count requests to run again per callback and widget, enter each route hidden, wait until it has mounted, then resize it over 10 s.
3. Make the right rail wait for the layout its sections wait for; pin it with a test that fails first.
4. Prove the check on both loops, walk every route with the fix, and compare the affected suites with unchanged code.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Built the check ADR-385 rule 3 asks for and fixed two loops in Console's right rail. Reading for the check found the first; the pull request's review found the second.

- **First loop:** TASK-47241 left a waiting section scheduled until a layout comes. Console's right rail re-queued itself after every refresh while any section was scheduled, so under held updates the loop had moved one level up. On the real application, hidden with the Inspector open and resized, the rail ran 3,646 to 3,837 passes in 10 s and the application used 6.3 to 6.8 CPU-s; with the fix it used 4.0 to 4.3 CPU-s (3 runs a side, same time).
- **Second loop:** with content exactly one row taller than the body, the rail hid its fold hint, measured geometry that was never laid out, and showed it again: 330 to 792 passes in 2.5 s at 180x120. `dev` has it too.
- **Fix** (`UI/Console_Modules/right_rail.py`): the outer pass waits on `screen_layout_refresh_signal` when a section does (new `ConsoleBoundedSection.reconcile_waits_for_layout`) and after its own hint changes, unless a refresh will lay the screen out (new `layout_follows_refresh`, which the sections use too). It stays scheduled meanwhile (the fleet reveal reads that flag), and unsubscribes on unmount.
- **Check** (`Tests/ProductionApp/test_hidden_host_routes.py`, `--run-slow`): the real application over all 27 registered routes in 7 shards. Each route is entered while hidden, given time to mount, then resized four times over 10 s. Fails when one callback of one widget is asked for more than 100 times on entry or at one size; healthy routes reach 20, the loops 330 or more. The counter is `Tests/requeue_counter.py`, with its own tests. A first version missed the loop because its resizes arrived while Console was still mounting.
- **Proof:** it fails with the rail's section wait taken out, with TASK-47241's condition taken out, and, at 180x120, with the hint's wait taken out. With the fixes all 27 routes pass.
- **Other callbacks:** 41 were found by scanning the source for functions that ask to run again after refresh, directly or through a second callback. Besides the three fixed ones, 13 have no retry limit; they wait for a widget to mount, repeat once, or repeat only while a title changes. The list is in the pull request.
- **A hold that ends without a refresh** now leaves the rail stale until something else refreshes the screen; the loop used to wake it. Console's own two short holds do not end that way; the recovery-profile hold (`app_lifecycle.py`) was not tried.
- **Without a hold:** behind an opaque screen plus a second one, forcing a section's height made the old rail loop without end (about 1,500 passes and one CPU-s a second; 1 pass with the fix). The product never forces a height there. Ordinary content changes gave the old rail bursts of up to 494 passes in one second, against at most 5. Behind a dialog the rail settles about as fast as before; under two screens it may wait until Console is uncovered, and then looks settled as soon as before (median 0.4 s on both sides).
- **Not covered:** open dialogs, long conversations and content arriving while hidden; other terminal sizes; loops in workers, asyncio tasks, messages or `refresh(layout=True)`; Linux and macOS. No CI lane is known to run the slow walk to its end.
- **Tests:** the affected Console suites and `Tests/Architecture` were compared with unchanged code on a loaded machine. Every test that differed, or that failed on dev only because an earlier test had, was repeated on both sides or has a failure of its own on dev; I found none that fails because of this change. `test_a_landing_while_hidden_is_revealed_once_laid_out` is timing-sensitive on both: it failed only here in one comparison and in its rerun, then once a side in 52 repeats. A small effect under load is not ruled out.
<!-- SECTION:NOTES:END -->
