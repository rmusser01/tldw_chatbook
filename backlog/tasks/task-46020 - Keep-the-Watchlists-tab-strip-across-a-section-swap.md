---
id: TASK-46020
title: Keep the Watchlists tab strip across a section swap
status: Done
assignee:
  - '@claude'
created_date: '2026-12-11 22:40'
updated_date: '2026-12-12 17:36'
labels:
  - watchlists
  - ui
  - bug
  - follow-up
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
TASK-45540 stopped header-only refreshes from replacing the Watchlists section tab strip, because a tab press queued on a replaced button is lost: `Button.press` posts `Pressed` to the button itself. A section swap still rebuilds the strip. A second tab press made during a swap (measured at about 250 ms for Artifacts) can be lost the same way, so the user clicks a tab and stays on the section they just left. Found by the local review of the TASK-45545 branch.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A section tab press made while a section swap is still in progress switches to the pressed section, shown by a test that fails on the current product
- [x] #2 The active tab still shows which section is active after any swap
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce a press landing between the swap's body and its header.
2. Keep the tab strip mounted across a swap: move its active mark, and replace only the markers below it.
3. Keep the swap's batching, failure fallback and focus rules.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The centre header is now its own widget, `WatchlistsCentreStatus` (`UI/Watchlists_Modules/watchlists_tab_strip.py`, beside the strip it owns; a module of its own went over the startup preimport budget). Its `show(section, markers)` moves the strip's active mark in place and replaces what is below it. Header-only refreshes (TASK-45540) and section swaps share it, so no path rebuilds the tabs while the workbench stays mounted.

- **Workbench:** `apply_section_view` takes `prepare_header` instead of `rebuild_header`/`header`. It runs before any DOM work, so a marker that cannot be built still leaves the old view whole; the update it returns runs after the body, inside the same batch.
- **Focus:** a clicked tab keeps its focus through the swap. `z` there is still refused, because `action_toggle_region` acts only on the focused widget's own region and the strip is in none. The `_focus_in_centre_header` flag that once served this has had no reader since 3cd3f5bd72 (2026-08-23), so it is deleted; the tests that asserted the flag now assert focus and behaviour.
- **Size ratchet:** #4143 had taken `watchlists_collections_screen.py` to 14,385 lines against a budget of 14,311, which turned `test_module_size_ratchet.py` red on dev. Moving the header code out, with TASK-46220's change, brings it to 14,223, and the row is lowered to match.

**Tests.** `test_a_tab_press_made_during_a_section_swap_lands` presses a second tab between the swap's body and its header; on dev the press is lost. `test_every_section_swap_marks_its_own_tab_and_only_it` covers AC #2. `test_a_swap_whose_header_cannot_be_built_leaves_the_old_view_whole` pins the fallback. `test_watchlists_cold_read_swap.py` now observes the new header step for its one-batch rule.

The sidebar's own buttons still lose a press made while the sidebar rebuilds: TASK-46250.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
A section tab pressed while a section swap is still running now switches to that section, because the tab strip survives the swap. The screen file is back under its size budget.
<!-- SECTION:FINAL_SUMMARY:END -->
