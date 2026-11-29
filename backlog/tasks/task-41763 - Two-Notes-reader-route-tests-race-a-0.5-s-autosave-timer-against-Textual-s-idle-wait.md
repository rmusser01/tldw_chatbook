---
id: TASK-41763
title: "Two Notes reader route tests race a 0.5 s autosave timer against Textual's idle wait"
status: Done
assignee: ['@claude']
created_date: 2026-11-18 16:14
updated_date: '2026-11-29 06:47'
labels:
- follow-up
- architecture-review-2026-10-25
- library
- tests
- flaky
priority: low
references:
- Tests/UI/test_library_notes_reader.py
- tldw_chatbook/UI/Library_Modules/library_note_autosave.py
- TASK-32298
- TASK-32456
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two tests in `Tests/UI/test_library_notes_reader.py` share a race:
- `test_reader_route_parks_dirty_note_selection_and_preview_without_saving` (`:1147`);
- `test_reader_route_invalidates_autosave_queued_before_park` (`:1232`).

Each patches `LIBRARY_NOTES_AUTOSAVE_SECONDS` to 0.5 (`:1200`, `:1281`), presses Notes, and asserts that the route's end re-armed the autosave timer (`:1210`, `:1296`). About 0.2 s of process CPU follows the arm, and `pilot.pause()` waits for the process to go idle. If the process gets less than about 40% of a core in that window, the timer fires first and clears `autosave_timer`, so the assert reads `None`. The arrangement has been on dev since 4f327279dc (2026-08-27).

**A different race on the same two nodes.** TASK-32298 (In Progress) owns `test_reader_route_invalidates_autosave_queued_before_park` for a whole-file failure: `KeyError: "No 'text-area--gutter' key in COMPONENT_CLASSES"`, raised when the Notes editor's `TextArea` repaints during its teardown at the Notes -> Media switch. Its product guard, a batched Library canvas teardown, is TASK-32456. That is a style-teardown race, not this timer race. TASK-32298's notes also saw this task's assertion fail: wrapping the teardown in `app.batch_update()` shifted the timing and broke `test_reader_route_parks_dirty_note_selection_and_preview_without_saving` at `assert screen._notes_state.autosave_timer is not None`.

**Evidence.**
- **Root-cause investigation, 2026-11-17** (for the media series, on the chain over dev 5e3c8b2bd4):
  - paired concurrent runs at load 38-70 passed 1 of 6 on each tree, and all 6 pairs agreed;
  - a CPU co-tenant thread made both trees red, 2 of 2.
- **Re-check, 2026-11-18,** at dev 908e9840aa under the private-profile marker at `-n 3`: both tests were red in 2 of 2 rounds (load 16-49), each with `autosave_timer` `None`.

Locally the file stops at `RecoveryRequired` without the marker, and no PR lane runs it. That is how, for an afternoon, the failure was mistaken for a slice 3.2 regression.

**A second, latent race.** The timer armed on typing is really 10 s, not 3600: the burst max-wait caps it (`library_note_autosave.py:107`). A Media round trip longer than 10 s therefore saves before the park, and `save_calls == []` fails.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Both tests pass 5 of 5 with a CPU co-tenant thread running from the Notes press to the assert
- [x] #2 Over 10 runs of each at -n 4 under load (under the private-profile marker if they still stop at RecoveryRequired locally), none fails at an autosave_timer assertion, with the load recorded; a text-area--gutter KeyError counts against TASK-32298, not this task
- [x] #3 Their assertions still check the park, the preview, the re-armed timer and that nothing saved before the park
<!-- AC:END -->

## Implementation Plan

(Written with the notes, after the work; the rules ask for it before.)

1. Run both tests under a temporary marker with a CPU co-tenant thread from the Notes press to the assert, on dev's file (red).
2. Hold both autosave delays (debounce and burst max wait) at an hour, and fire the armed timer's own callback where the tests waited for the 0.5 s timer.
3. Repeat with the co-tenant (5 each) and without it (10 each), and plant the faults the assertions are for.

## Implementation Notes

Neither test waits on a real autosave delay any more.

- `_no_autosave` (the existing helper in `Tests/UI/library_quit_guard_support.py`; review 1 replaced a second copy of it) sets `LIBRARY_NOTES_AUTOSAVE_SECONDS` and `LIBRARY_NOTES_AUTOSAVE_MAX_WAIT_SECONDS` to 3600. A re-run with it: 10 of 10 with the co-tenant (load 17-20), and both tests red without the re-arm. The first used to be 0.5 for the return route, which is the race. The second was left at 10 s, which is the latent race: it capped the typed timer, so a Media round trip over 10 s saved before the park.
- `_fire_autosave_timer` runs the armed timer's own callback, which the second test already did by hand. Both tests call it after the route-end assertions, so the re-armed timer still has to lead to exactly one save.
- Every assertion is kept: the park, the preview, the cleared and the re-armed timer, the one re-arm call, and no save before the park or at the route's end (AC#3).

**Evidence** (macOS, `run.sh`, `-n 4`, under a temporary `bootstrap_profile` marker, `rep` parameter and co-tenant thread, all removed; without the marker the file still stops at `RecoveryRequired`):

| file | run | load | result |
|---|---|---|---|
| dev | co-tenant, 5 of each | 8-9 | 10 of 10 red: `assert None is not None` at the `autosave_timer` assertions |
| head | co-tenant, 5 of each | 9 | 10 of 10 pass (AC#1) |
| head | 10 of each | 34 | 20 of 20 pass (AC#2) |
| head | 10 of each | 10 | 20 of 20 pass |

No `text-area--gutter` KeyError (TASK-32298) came up in these runs.

Faults planted in `library_screen.py` (reverted): without the re-arm on the Notes route, both tests go red (`autosave_timer` `None`; `rearm_calls` 0); with the park keeping the timer, both go red (`assert Timer(3600, ...) is None`; the note saved before the park).

**What the tests no longer cover.** That a real 0.5 s timer fires by itself after a revisit. `Tests/UI/test_library_adaptive_reader_closeout.py::test_closeout_single_app_route_cycle`, on a PR lane (`derived-artifacts.yml:1568`), covers the return: the re-armed timer's own save (at the 0.05 s minimum delay, its max wait having passed). With the re-arm removed it goes red ("Returning to Notes did not save the parked draft at once"). An earlier version of this note cited `test_a_note_left_dirty_by_a_rail_switch_is_autosaved_on_return`, which types after the return and stays green without the re-arm.

File: `Tests/UI/test_library_notes_reader.py`.
