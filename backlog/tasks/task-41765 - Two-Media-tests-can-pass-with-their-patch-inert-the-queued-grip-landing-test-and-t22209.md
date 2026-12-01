---
id: TASK-41765
title: "Two Media tests can pass with their patch inert: the queued-grip landing test and t22209's counting wrapper"
status: Done
assignee: ['@claude']
created_date: 2026-11-18 16:14
updated_date: '2026-11-29 05:52'
labels:
- follow-up
- architecture-review-2026-10-25
- library
- tests
priority: low
references:
- Tests/UI/test_library_media_side_by_side.py
- Tests/UI/test_library_media_reader_match_nav_t22209.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two Media tests can pass even when their patch never takes effect.

**The queued-grip landing test.**
- `Tests/UI/test_library_media_side_by_side.py::test_compact_media_empty_page_landing_survives_a_queued_grip_focus` (`:657`) reproduces TASK-40293's grip parking. It replaces the controller's `_reset_library_media_reader_to_no_selection` with `reset_then_park_on_grip` (`:682-692`), but never asserts that the replacement ran.
- When TASK-36952.3.3 moved the reset into the controller, the patch's screen receiver went stale. The rebase agent's probe showed the test still green with 0 interceptions.
- The rb4 rebase fixed the receiver. Its review (2026-11-17, finding M3) left the missing assertion as a follow-up, because ruling R1 allowed only receiver edits in the slice.
- The test is on a PR lane (`scripts/ui_pr_gate_census.txt:3100`). CI therefore runs a test that can pass without reproducing the race it was written for.

**t22209's counting wrapper.**
- In `Tests/UI/test_library_media_reader_match_nav_t22209.py`, `_wrap(module, name, key)` (`:103-113`) returns silently when `module` has no `name`.
- After a move, a stale wrap counts nothing, and the counts the test asserts lose their subject without an error (TASK-36952.3.6 report).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The queued-grip test fails when its patched reset never runs
- [x] #2 t22209's wrapper fails when the name it wraps is missing
- [x] #3 Each change is shown red with its patch made inert and green as committed, and the queued-grip test stays on its lane
<!-- AC:END -->

## Implementation Plan

(Written with the notes, after the work; the rules ask for it before.)

1. Queued-grip test: record each run of the patched reset and assert at least one before the landing assertions.
2. t22209: let `_wrap` raise on a missing name, count the two seams apart, and submit the query inside the counted block so each wrap is seen to run before the zero-per-click assertions.
3. Show both red with their patch inert, and green as committed.

## Implementation Notes

Both tests now fail when their patch does nothing.

- **Queued-grip test.** `reset_then_park_on_grip` records its run, and the test asserts the record between its two landing checks. The census entry is unchanged, so it stays on its lane.
- **t22209.** `_wrap` uses a plain `getattr`, so a missing name raises `AttributeError`; the two wraps sit inside the `try`, so a failed second wrap still restores the first. The counts are kept per seam (`controller`, `widget`; the dead `renderable` and `plan` keys are gone), the query is submitted inside the counted block, and `_assert_wraps_live` requires each wrapped scan to have run by then. The zero-per-click counts are differences, so the submit's own passes do not change them.

**Evidence** (macOS, `run.sh`, `-n 4`, load 17-24; the two t22209 tests carry TASK-41772's marker, which is the next commit):
- green as committed: 3 passed;
- patch put on the screen instead of the controller (the stale receiver of TASK-36952.3.3): red on "The patched Reader reset never ran.";
- a missing name in `_wrap`: red on `AttributeError: ... has no attribute 'find_content_matches_gone'`, both tests;
- a wrap on a module the product does not call through: red on "A wrapped scan never ran: {'controller': 1, 'widget': 0}.", both tests.

**Third seam (review 1, 2026-11-29).** `Widgets/Library/library_media_viewer.py` also imports `find_content_matches` (`:37`, used at `:760`, `:1276`, `:1467`). t22209 now wraps it too, and `_assert_wraps_live` requires it: opening the Find bar runs it, with an empty query. The zero-per-click counts did not change. With the viewer's import renamed (temporary edit) both tests go red on `AttributeError: ... has no attribute 'find_content_matches'`.


Files: `Tests/UI/test_library_media_side_by_side.py`, `Tests/UI/test_library_media_reader_match_nav_t22209.py`.
