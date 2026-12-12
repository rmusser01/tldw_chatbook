---
id: TASK-46080
title: Fix five Tests/Watchlists tests that still race under heavy load
status: To Do
assignee: []
created_date: '2026-12-12 05:45'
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
- [ ] #1 Each of the five failures is traced to its cause from the test's own state at the moment it failed
- [ ] #2 Each test waits on, or scopes its spy to, exactly what it asserts, so the failure no longer occurs in repeated whole-directory runs at -n 6 under load of 30 or more
<!-- AC:END -->
