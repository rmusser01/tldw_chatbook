---
id: TASK-46080
title: Fix five Tests/Watchlists tests that still race under heavy load
status: Done
assignee:
  - '@claude'
created_date: '2026-12-12 05:45'
updated_date: '2026-12-12 17:36'
labels:
  - tests
  - flaky
  - watchlists
  - follow-up
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45545 made Tests/Watchlists deterministic at the loads it was verified under. On 2026-12-12, TASK-45990 ran the whole directory at -n 6 four times on dev 3a9adfec6a, at load 18 to 47 (one run per row below). Five other tests failed once each. None of the failures involved the private SQLite helper, and the macOS read refusals did not cause them. They are timing faults in the tests, or one too-broad spy, so they still turn the directory red at random under heavy load.

| Load | Test | Assertion |
|---|---|---|
| 18 to 20 | `test_watchlists_artifacts_pane.py::test_audio_file_is_playable_never_probes_the_filesystem_for_an_unsafe_path` | `an unsafe path must never be probed with .exists()`. The spy on `Path.exists` caught `.../unbound-owner`, the bootstrap admission's own marker. The spy is process-wide, so another thread's call counts. |
| 24 to 26 | `test_watchlists_collections_screen.py::test_deleting_a_watchlist_never_orphans_its_sources_into_invisibility` | `assert set() == {1, 2}` |
| 26 to 30 | `test_watchlists_collections_screen.py::test_entering_server_read_hides_local_reader_navigation_without_queries` | `#wl-tree-node-watchlist-1` still present |
| 26 to 30 | `test_watchlists_collections_screen.py::test_last_unread_item_keeps_contextual_feed_and_reader_pinned` | `assert False` |
| 30 to 47 | `test_watchlists_rules_pane.py::test_rules_pane_new_rule_form_posts_request` | `NoMatches: '#label' on SelectCurrent`. The Select was not yet mounted. |

The logs are in TASK-45990's scratch runs, hp-1, hp-3, hp-5 and hp-7.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each of the five failures is traced to its cause from the test's own state at the moment it failed
- [x] #2 Each test waits on, or scopes its spy to, exactly what it asserts, so the failure no longer occurs in repeated whole-directory runs at -n 6 under load of 30 or more
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Trace each failure from its traceback and the state it asserted on.
2. Fix the shared cause where the tests share one, then the individual orderings.
3. Run the whole directory repeatedly under load, on Linux as well, where macOS read refusals cannot interfere.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
**Causes.**
- `test_last_unread_item…`: a product bug, TASK-46220. The sidebar's count reload started when the read-status write was dispatched, so a slow write was counted before it landed and never again. Its wait was also too short: `_wait_until` counted 140 idle `pilot.pause()` calls. A bare pause returns at once while the process is idle, and it is idle while it waits on a thread or a helper process. Three files carried copies of that helper, and 35 inline loops did the same. `Tests/Watchlists/waits.py` has one time-bounded `wait_until` that replaces them, and the four `_until` copies and the pagination helper now use it too. The bounded wait is what exposed the bug: a full 20 s passed with the old count.
- `test_deleting_a_watchlist…`: the scope moves first; the rows and the rail follow with the tree reload the delete starts. It waits for both.
- `test_entering_server_read…`: one surface drain swaps the section, which mounts the marker the test waited on, and only then rebuilds the rail. It waits for the rail.
- `test_rules_pane_new_rule_form…`: the form's Selects were in the DOM but not mounted. It waits until both are.
- `test_audio_file_is_playable…`: the spy on `Path.exists` is process-wide and caught another thread's check of the bootstrap's own marker; alone, with cold caches, the test passes. It now asserts that the unsafe path was never probed.

**Found by the load runs and fixed the same way:** the rail buttons are pressed through `_press_rail`, once enabled with no rail rebuild pending (7 sites); the "new items" pill, the star's glyph and label, the stored undo batch, the failed-undo toast and the item status `m` flips are waited on; the sources-pane tests wait for what each press does, and press one button at a time where they assert the order (12 sites). Three "this never happens" checks counted idle pauses as well, so they could pass before the work ran; they now wait for the work first.

**Load runs.** In an ubuntu:24.04 container (Python 3.12.3, 18 CPUs), whole Tests/Watchlists at -n 6 against 28 low-priority CPU spinners, load 35 to 37: three runs in a row, 1069 passed and none failed each time. The runs before them found the further races above and TASK-46220.

Three whole-directory runs at once in that container, on an overloaded host, failed 80, 105 and 46 tests. Of the 234 failures and errors whose cause the logs name, 226 were the private SQLite helper's own 5 s budget running out: overload, which no test wait can fix. Five more were the star and undo races, since fixed, two a 10 s table wait expiring, and one a teardown error. None was one of the five tests.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Five racing tests, and the idle-tick wait behind most of this directory's remaining flakiness, now wait on exactly what they assert, bounded by time. One of the five was right: it had found a product bug, fixed as TASK-46220.
<!-- SECTION:FINAL_SUMMARY:END -->
