---
id: TASK-31881
title: >-
  Library screen-navigation media route round-trip lands on the wrong screen
  intermittently
status: To Do
assignee: []
created_date: '2026-09-06 18:13'
labels:
  - library
  - tests
  - flaky
  - pre-existing-red
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_screen_navigation.py::test_media_route_round_trips_to_the_library_media_row fails intermittently with assert 'Screen' == 'LibraryScreen' -- the route lands on a bare Screen instead of LibraryScreen. It reproduces on trees that do not contain the Library media extraction, so it is a dev-side route-landing race, not extraction fallout. It belongs to the same test_screen_navigation.py family the Library-decomposition recipe has been documenting as run-to-run flakiness since wave 3; this task is to find the actual race rather than keep re-dispositioning the name every wave.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The mechanism of the wrong-screen landing is identified and stated (what wins the race against the route push, and why the assertion can observe the intermediate screen)
- [x] #2 test_screen_navigation.py::test_media_route_round_trips_to_the_library_media_row passes 10 of 10 isolated single-node runs
- [x] #3 The sibling route-landing names the recipe records for this file are re-measured after the fix and their status recorded (fixed by the same cause, or still flaky for a different one)
- [x] #4 recipe backlog/docs/library-decomposition-recipe.md section 7's entry for this test is updated or removed to match the outcome
- [ ] #5 The first wait in this test, in each AC#3 sibling that posts a route on the splash-free path, and in `test_study_screen_escape_returns_to_library_study_staging_canvas` waits for `_initial_screen_pushed`.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Filed by the wave-7 (media) Library-decomposition wave close. Measured rates, single-node isolated runs:

  branch (wave-7 tip)            5 failed / 5 runs
  isolated parent 78186d159      2 failed / 3 runs

Same assertion on both trees, so pre-existing rather than wave-caused. In the batch that surfaced it, a RAG-named sibling (test_search_route_lands_on_library_rag_canvas) was the BASELINE-unique failure while this media-named one was the branch-unique -- the bidirectional signature recipe section 7 calls independent evidence of run-to-run flakiness. Related documented names in the same file: test_search_route_round_trips_to_the_library_rag_row, test_library_screen_round_trip_returns_to_landing_with_rag_draft, test_generic_library_entry_lands_hub_on_first_visit. Provenance: wave-7 task 3 report section 9.1 (.superpowers/sdd/2026-09-06-library-decomposition-wave7-media/task-3-report.md).

Close-out, 2026-12-11 (branch docs/backlog-close-out-fixed-flake-tasks, base origin/dev 647f3e6484). No code changed here. The waits were repaired by 942ee7fe52 (2026-11-16, TASK-41127), and 4a5bb0d341 (2026-11-18, TASK-41506) stopped this file's real-app nodes from playing the boot splash.

**AC#1, mechanism.** The test asked for a route before the app would accept one.
- The app drops every navigation request until `_initial_screen_pushed` is True. `app_navigation.py`'s startup guard logs "Ignoring navigation to ...: initial screen not yet mounted" and returns, with no retry.
- During boot, `app.screen` is Textual's default `Screen`. While the splash plays, the splash is a widget on that screen. After it, `_push_initial_screen` pushes the configured screen and only then sets the flag.
- The old test waited 150 x `pilot.pause(0.02)` for the screen type to change, then posted `NavigateToScreen("media")` whether or not it had changed. A pause count is not a time budget: nominally 3 s, it really lasts as long as the host makes it (6 to 22 s in the probe below). Meanwhile the default splash has been 7 s since ac3777f658 (2026-09-03, three days before this task was filed), and the push after it takes longer on a loaded host.
- When the loop ran out first, the route was dropped. The second 150-pause loop also ran out with no new screen, and the assert read the default screen: `'Screen' == 'LibraryScreen'`. The 2026-09-14 evidence below fits: its message was "app never mounted its initial screen".
- 942ee7fe52 made every wait in this family a 15 s wall-clock `_settle`. TASK-41127 measured the search-route sibling at 0 of 3 with the old loops at load 46, and passing with 30 s.

Probe of that mechanism. A temporary test file, deleted before this commit, replayed the pre-942ee7fe52 waits (150 x `pilot.pause(0.02)`) on today's tree. It ran 3 times, each with and without the splash, and recorded the screen and `_initial_screen_pushed` at the moment the route was posted. Same runner and host as below, 17:09 to 17:13.
- With the splash, 1 of 3 runs failed. Its first wait ran out after 6.7 s with the default `Screen` still current and the flag False, so the route was dropped. When the second wait ran out (31.2 s), the app was still on its initial `ChatScreen`. In the two passing runs the 150 pauses took 19.2 s and 21.7 s, past the splash, and the flag was True when the route was posted.
- Without the splash, 3 of 3 runs passed. The flag was already True when the route was posted (first wait 6.0-6.4 s).
- So the failure is a route posted while the splash is still up, which the app drops. Here the 150 pauses took 6 to 22 s, so whether they outlast the 7 s splash and the push depends on the host's timing. The 15 s `_settle` and the splash-free boot each remove it.

**Remaining work, owned by this task.** The test's first wait (`Tests/UI/test_screen_navigation.py:5576` at 647f3e6484) still keys on `type(app.screen)`, not on `_initial_screen_pushed`. That is the race the same file's `_wait_for_initial_screen` docstring (:6433) describes. `push_screen` puts the initial screen on the stack before it finishes mounting and before the flag is set. A route posted in that window is still dropped, which is the same failure; the assert would then name the initial screen, not `Screen`. No run here showed it. The window exists only on the splash-free path, where `_run_no_splash_post_mount_setup` pushes the initial screen from its own task. The fix is criterion #5: make this first wait, and the same first wait in each sibling that posts a route on that path, wait for `_initial_screen_pushed` (for example through `_wait_for_initial_screen`). It is not made here, because this change is notes-only.

**AC#2.** 10 of 10 single-node runs passed, each in its own process: `run_private.py <worktree> Tests/UI/test_screen_navigation.py::test_media_route_round_trips_to_the_library_media_row -q -p no:xdist`. They ran from 15:48 to 16:02, pytest time 51-63 s each. Windows 10, private-profile runner (`run_private.py` -> `Tests.windows_private_fixture_runner`). Machine load, from `typeperf "\Processor(_Total)\% Processor Time"` every 10 s on 20 logical CPUs: min 70, median 90, max 98 %. Other sessions' test runs made most of it; this work added two pytest processes at most.

**AC#3, siblings.** Each was run 5 times, one process per run, with the same command shape (`-q -p no:xdist -rA`) on the same tree. Every run passed:
- test_search_route_round_trips_to_the_library_rag_row (two cases per run): 5/5, CPU median 82 %
- test_library_screen_round_trip_returns_to_landing_with_rag_draft: 5/5, median 76 %
- test_generic_library_entry_lands_hub_on_first_visit: 5/5, median 72 %
- test_generic_reentry_returns_to_library_landing: 5/5, median 58 %
- test_skills_route_lands_on_library_with_skills_row_selected: 5/5, median 58 %
- test_search_all_palette_command_lands_on_library_with_honest_toast: 5/5, median 64 %
- test_search_route_lands_on_library_rag_canvas: 5/5, median 66 %
- test_boot_with_search_default_tab_lands_on_library_rag_canvas: 5/5, median 68 %
- test_prompts_route_lands_on_library_with_prompts_row_selected: 5/5, median 64 %
- test_boot_with_prompts_default_tab_lands_on_library_with_prompts_row_selected: 5/5, median 69 %

The two Prompts nodes still boot with the 7 s splash (`_build_test_app`), so they also show that the 15 s `_settle` alone covers the splash on this host.

The CPU minimum across these runs was 49 % and the maximum 94 %. Status: the observed failure is fixed by the same cause. 942ee7fe52 replaced the same fixed pause loops in each of these tests (the two `generic_*` tests wait through `_wait_for_initial_screen`, whose 150-pause loop the same commit replaced with `_settle`). No sibling showed a different failure. Five of them share the first-wait race above: the two search-route nodes, the library round trip, Skills and the search-all palette command. Each boots splash-free (`_build_unsplashed_test_app`) and waits on the screen type before it navigates. The others do not share it:
- The Prompts-route node waits the same way but boots with the splash (`_build_test_app`). On that path `_push_initial_screen` is awaited inside the App's `on_splash_screen_closed` handler (`app.py:5640-5665`). Textual runs the App's handlers one at a time on its single message task, so a `NavigateToScreen` posted after the screen changes waits in the queue until the flag is True. What remains on that path is only the 15 s budget expiring during a slow splash.
- The two `generic_*` nodes already wait for the flag.
- The two `boot_with_*` nodes post no route.

The recipe's other name for this file, `test_files_back_navigation_workspace_contract_matches_real_workspace`, is an AST contract check, not a route landing, so it was not re-run.

**AC#4.** The recipe's section 7 entry for this test is removed (`backlog/docs/library-decomposition-recipe.md`, Wave-7 Task 3). The heading above it now names the one remaining name. It says the media round trip stopped failing after 942ee7fe52 (wall-clock waits) and 4a5bb0d341 (splash-free boot), and that this task stays open for the first-wait race.

**Status after review (2026-12-11): left open, To Do.** Its history has only ever been To Do. The four original criteria are met as worded, so they stay ticked:
- the mechanism is stated (#1);
- 10/10 isolated runs passed (#2);
- the siblings are re-measured with their status recorded (#3);
- the recipe entry is removed to match the outcome (#4).
Criterion #5 was added after review for the remaining work above, and it is unticked. It also names `test_study_screen_escape_returns_to_library_study_staging_canvas` (:5114, first wait :5127 at 647f3e6484): it is not one of the recipe's AC#3 siblings, but it boots splash-free, waits on the screen type and then posts `NavigateToScreen("study")`, so it has the same window. The first wait at :5576 is still a live path to the same dropped-route failure, and the task closes when #5 is met.
<!-- SECTION:NOTES:END -->

**More evidence — task-32461 fix round (2026-09-14), same file, same assertion.**
Two node ids, run twice minutes apart on the SAME unmodified tree, isolated
(`pytest <two node ids> -q -p no:cacheprovider --timeout=300`):

    Tests/UI/test_screen_navigation.py::test_boot_with_search_default_tab_lands_on_library_rag_canvas
    Tests/UI/test_screen_navigation.py::test_search_route_round_trips_to_the_library_rag_row
      run 1: 1 failed, 1 passed
      run 2: 2 failed

The failure is `AssertionError: assert 'Screen' == 'LibraryScreen'` with
"app never mounted its initial screen" — the boot-mount race this task names,
not a route assertion. Full-file runs on the same tree: 40 failed / 102 passed
vs 36 / 106 with a three-line diff that no boot test touches, and the two extra
names both from this family. Cost: a library_screen.py change had to run this
file twice (~4 min each) plus four isolation runs to clear its own name set.
