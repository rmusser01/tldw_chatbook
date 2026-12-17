---
id: TASK-46630
title: Find why the Watchlists Runs Inspector sometimes never shows a selected run
status: Done
assignee:
  - '@claude'
created_date: '2026-12-13 08:30'
updated_date: '2026-12-16 23:25'
labels:
  - watchlists
  - flaky-test
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`Tests/UI/test_watchlists_inspector.py::test_selecting_run_updates_inspector_actions` opens the Runs section, selects a run with `RunsPane.select_run_by_id`, and expects the Inspector to show the run's actions (`#inspector-stage-console-button`). It waits with bare `pilot.pause()` calls. That kind of wait is not bounded by time (see TASK-46080), so the test fails intermittently.

The selection may also be lost outright, which would be a product race and not only a test one. TASK-46250's Linux runs (Ubuntu container, Python 3.12.3, 2026-12-13) found:
- the test failed 3 times in 8 runs on that branch and 0 in 7 on dev;
- in a probe that waited up to 40 pauses on dev `cad94fb818`, one run in six never showed the actions at all;
- focus was on the navigation bar throughout, so the sidebar focus change in TASK-46250 never ran.

Found while doing this task (2026-12-16): the Inspector's selector-saving tests in the same file failed the same way, with the selected source never reaching the Inspector. That one is a product bug in the Sources pane's arrival selection, so it is covered here too (ACs #4 and #5).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The cause of a selected run's actions not appearing is known: a test-only race, or a product race in which the selection is lost
- [x] #2 If it is a product race, selecting a run always shows its actions, proven by a test that fails before the fix
- [x] #3 The test waits for the actions with a time-bounded wait, and passes 20 runs in a row under load
- [x] #4 A source the Sources pane selects on arrival reaches the Inspector even when the pane is built with its sources already loaded or gets them while it mounts, proven by tests that fail before the fix
- [x] #5 The Inspector tests that select a real source wait for it with a time-bounded wait, and the selector-saving tests pass 20 runs in a row under load
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Hold the screen's own Runs load at a gate in a probe, and force each order of "load lands", "test seeds the pane" and "test selects", to see which one loses the selection.
2. Runs test: let the loader supply the run (the scope service's `list_runs`), wait for it and for the actions by time; add a test that a run selected while a reload is in flight stays selected.
3. Sources (found on the way): trace the lost selection, fix it in the pane, red-first tests at widget and screen level; make `_select_real_source` wait by time.
4. 20 runs in a row under CPU load, with a dev control; Watchlists suites against dev; gates; review.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Runs (ACs #1 to #3): test-only.** A probe held the screen's own Runs load at a gate and forced each order. A load landing after the test had written `runs_pane.runs` and before it selected wiped the test's rows (0 rows, no selection), so the select found nothing. A reload that lands after a user selection keeps it, because `_load_runs_for` touches the selection only for a pending deep-link target. `test_a_run_selected_while_the_runs_reload_is_in_flight_stays_selected` pins that: forcing the deep-link branch makes it time out. `test_selecting_run_updates_inspector_actions` now lets the scope service's `list_runs` supply the run and waits for it and for the actions with `until`.

**Sources (AC #4): a product bug.** `SourcesPane.compose()` picks the first visible row on arrival, and `watch_selected_source` posts `SourceSelected` only once the pane is mounted. A row picked earlier was never announced: highlighted, with Preview and Check now armed, while the Inspector showed nothing, and a click on it changed nothing because it was already selected. Two windows reach it:
- the pane is built with its rows already loaded (returning to Sources after a tree scope change cleared the selection), and the first compose picks the row;
- rows land while the pane's end-of-Compose flush is running. That flush has already copied its queue, so the recompose they request waits for the flush at the end of the Mount dispatch: after every `on_mount` and before Textual marks the pane mounted. A first fix in `on_mount` missed this one: 5 of 30 loaded runs still failed.

The pane now queues the announcement with `call_later` whenever it picks the row before mount; the callback runs after mounting and only if the row is still selected. Tests: `test_an_arrival_selection_made_before_mount_is_still_announced`, `test_an_arrival_selection_made_while_mounting_is_still_announced` (fails against the `on_mount` fix every time), `test_a_selection_seeded_by_the_screen_is_not_announced_back`, `test_an_arrival_selection_cleared_before_it_is_announced_stays_silent` (fails if the callback posts without its re-check), and at screen level `test_returning_to_sources_shows_the_arrival_source_in_the_inspector`. With the `call_later` line removed, the three arrival tests fail.

**Waits (AC #5).** `_select_real_source` waits by time for the row, for the Inspector's entity and for the rebuilt selector field. `test_the_editor_renders_only_for_url_family_sources` also failed under load (2 in 45 runs): its absence checks ran while the Inspector, which recomposes on every entity change, still showed the previous source's widgets. `_until_inspector_shows` waits for the widget with everything in the Inspector mounted and, where the previous subject showed the same widget, for the new subject's title; the Runs tests and the editor test use it. The selector-saving tests' post-save waits are `wait_until` instead of 40 pauses.

**Evidence** (macOS, scratch-profile runner, dev `fd49272928`):
- every test this branch touches (22), 3 parallel loops of 7 runs under 10 CPU burners at load 53 to 77: 21 of 21 runs passed, on the code as merged (and 21 of 21 at load 31 to 50 before the review round tightened two waits);
- `Tests/Watchlists`: 1106 passed;
- all 23 Watchlists UI files at six workers: 5 tests that fail on dev pass here, including the selector-saving ones. Three others failed here and not in dev's run. Two pass 4 of 4 alone on both and are filed as TASK-47561. The third, `test_the_open_item_survives_a_reload_under_a_narrow_filter`, fails 4 of 6 alone on dev and is filed as TASK-47591.

Lessons: `backlog/docs/lessons-textual.md`, "A selection made before `is_mounted` turns true is never announced by an `is_mounted`-gated watcher".

**Modified or added files:**
- `tldw_chatbook/UI/Watchlists_Modules/sources_pane.py`: `compose()` queues `_announce_arrival_selection`.
- `Tests/UI/test_watchlists_sources_phantom_highlight.py`: four arrival-announcement tests.
- `Tests/UI/test_watchlists_inspector.py`: the Runs tests, the arrival screen test, `_select_real_source`, `_until_inspector_shows`, the editor test's waits and the selector-saving tests' post-save waits.
- `backlog/docs/lessons-textual.md`: the lessons entry.
- `backlog/tasks/task-47591 - *.md`, `backlog/tasks/task-47561 - *.md`: follow-ups filed.
<!-- SECTION:NOTES:END -->
