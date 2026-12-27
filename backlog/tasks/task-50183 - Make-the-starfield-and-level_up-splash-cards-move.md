---
id: TASK-50183
title: Make the starfield and level_up splash cards move
status: Done
assignee: []
created_date: '2026-12-26 18:20'
labels:
  - splash
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Three splash cards do not play correctly. Two look frozen when they start: the first ten frames of `starfield` and of `level_up` are identical. `starfield` first changes after about 0.8 s and then keeps its stars within about 8 cells of the centre, and `level_up` changes nothing until its hundredth frame. `starfield` is in the shipped `active_cards`. `Tests/Widgets/test_splash_screen_fixes.py` already describes the intended behaviour; both tests failed on `dev` and were marked as expected failures until this task. `chaotic_typewriter` raises `MarkupError` on some frames, or loses its text as the text settles.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 `starfield` stars travel from the centre towards the edges of the screen
- [x] #2 `level_up` shows visible progress before the first level-up
- [x] #3 `test_starfield_stars_traverse_screen` and `test_level_up_xp_bar_changes_every_frame` pass without the expected-failure mark
- [x] #4 Every `chaotic_typewriter` frame of a seven-second run at 100x32 parses, and the run ends with the title and subtitle in place
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce each fault over the full seven seconds with a fixed seed and clock.
2. Write tests that fail for those causes, and drop the two expected-failure marks.
3. Fix each card in place.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All three cards now play for their full seven seconds.

- `starfield`: the distance from the centre was linear and small, and every star started at the same depth, so they moved as one clump and restarted together. It now uses perspective, and the first stars start at every depth. Stars now cover the screen, which made its markup dearer to parse, so it also returns parsed content through `_grid_to_string`: about 7 ms of CPU per frame at 235x60, against 10 ms before this change.
- `level_up`: `progress` was never drawn. An XP bar with a percentage now shows it on every frame.
- `chaotic_typewriter`, crash: it built its own markup and closed `bold white` with `[/bold]`. It now uses `BaseEffect._grid_to_string`, like the other grid cards.
- `chaotic_typewriter`, lost text (not in the original report): positions were truncated, so a line that neared its place from the left or from above stayed one cell short, never counted as arrived, and faded out. This hid the crash on some seeds. Positions are now rounded.

Tests: `Tests/Widgets/test_splash_card_frame_contract.py` plays each card for seven seconds on its own clock; the subtitle is pinned because the shipped one is random. Each card was also played in the real `SplashScreen` widget at 100x32.
<!-- SECTION:NOTES:END -->
