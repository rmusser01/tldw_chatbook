---
id: TASK-45540
title: Find which Watchlists rebuild drops a section tab press
status: Done
assignee: []
created_date: 2026-12-07 20:38
updated_date: '2026-12-11 21:40'
labels:
- watchlists
- bug
- follow-up
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45539 retried a lost Notifications tab press in a test fixture. In the 12-07 nightly and 4 of 7 local runs, a press made right after the Watchlists screen opened never switched the section. The one captured failure showed the section still 'items', a different #wl-tab-notifications instance from the one pressed, and no inbox load. Every workbench rebuild replaces the tab strip (_build_centre_status_header), and Button.press posts Pressed to the old button. A user's click landing in that window would be lost the same way. Which rebuild runs after mount was not captured, and the race then stopped reproducing (0 of 138 later fixtures).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The rebuild that replaces the tab strip after a press is identified from captured evidence, or the task records that it cannot be reproduced after a bounded attempt
- [x] #2 If identified, a section tab press made during that rebuild switches the section, shown by a test that fails without the fix
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Record every tab-strip build with its caller and time relative to a Notifications press made right after the screen opens.
2. Drive the suspect rebuild beside a press to confirm it loses the press.
3. Keep the strip across that rebuild when the section has not changed, and pin it with a test that fails without the fix.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The rebuild is the post-mount header refresh. A header-only refresh now keeps the tab strip, so a tab press made beside it switches the section.

- Evidence, from two temporary probes (deleted):
  - Probe 1 opened the screen 24 times and recorded every strip build with its caller. In all 24, the last build before the press came from the drain's HEADER branch (`_drain_surface_refresh` -> `refresh_header_content`), 76 to 314 ms before the press. The race did not fire in those 24.
  - Probe 2 queued a header refresh right beside the press. The press was lost 5 of 5 times, with the pressed button detached and the section still `items`. Without the queued refresh, 5 of 5 switched.
- Cause: data that lands after mount queues a HEADER refresh. The callers are `_apply_snapshot_to_live_surfaces`, `_apply_tree_data_to_live_surfaces`, `_enter_server_read_recovery`, `_recover_local_read` and `_refresh_centre_header_for_scope`. `refresh_header_content` rebuilt `#wl-centre-status` whole, tab strip included. `Button.press` posts `Pressed` to the button itself, so a click queued before the rebuild died with the old button.
- Fix, in `watchlists_collections_screen.py`: the HEADER branch calls `_refresh_centre_status`.
  - When the mounted strip already shows the active section, it keeps the strip and swaps only the status markers below it.
  - Otherwise, or with no header mounted, it rebuilds the whole header as before.
  - `_centre_status_markers` is shared with `_build_centre_status_header`, so both paths draw the same markers.
- Test: `test_a_header_refresh_keeps_the_tab_strip_so_a_tab_press_lands` in `Tests/Watchlists/test_watchlists_scoped_rebuilds.py`.
  - It checks that a header refresh keeps the strip instance, and that a Sources press made beside a queued header refresh switches the section.
  - Without the fix, the identity check fails. With that check removed, the press check alone fails 3 of 3, and passes 3 of 3 with the fix.
  - The whole file passes (58).
- The 42 `Tests/UI` files that open the screen, run at -n 6 on this branch and on dev, fail about 400 tests each with `RecoveryRequired: raw_source_selection_changed`. That is the `Tests/conftest.py` profile guard, reported to its owner. The five branch-only failures came out as follows:
  - Two Evals tests pass alone on the branch.
  - The overlay test fails alone on dev too.
  - The Watchlists tab-order test failed 1 of 11 on each tree.
  - The typing test failed on dev in the other run.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
