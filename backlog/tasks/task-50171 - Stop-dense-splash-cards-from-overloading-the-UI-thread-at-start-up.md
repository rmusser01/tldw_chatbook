---
id: TASK-50171
title: Stop dense splash cards from overloading the UI thread at start-up
status: Done
assignee:
  - '@claude'
created_date: '2026-12-26 15:40'
labels:
  - performance
  - splash
dependencies: []
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The `digital_rain` splash card asks for a frame every 50 ms, but one frame takes 70 to 100 ms of UI-thread CPU at 100x32 and about 500 ms at 235x60. The splash plays over start-up for 7 s, so everything behind it is held up: a chat send took 29.0 s behind this card and 4.3 s behind a static one.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A `digital_rain` frame costs less UI-thread CPU than its interval at 100x32 and at 235x60
- [x] #2 `digital_rain` paints the same characters and styles as before
- [x] #3 Every card in the random pool is measured the same way, and those over their interval are listed
- [x] #4 A test fails when a dense card's frame goes back to a cost per cell, without reading a clock
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Measure the frame's CPU time by part (build, markup parse, paint) for every pool card at both sizes.
2. Fix the costliest part where the cards share it.
3. Compare painted cells between the old and new code for every pool card.
4. Add a test that counts work instead of timing it.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Building the frame was never the problem (0.4 ms). Two other costs were paid once per cell, about half each:

- **Parsing.** Each cell had its own markup tag, so 3,200 tag pairs were parsed per frame.
- **Painting.** Textual writes a unique `(x, y)` offset into the style of every segment. Its colour and ANSI caches are keyed by style, so every segment missed them. Merging equal runs alone left 37 ms at 100x32 and 148 ms at 235x60.

`BaseEffect._grid_to_string`, which about 40 cards already used, now returns a `SplashFrame`: parsed content with one span per style run, painted with shared styles. Its name is unchanged to keep the diff small. A frame that is not rectangular, is wider than its box or holds anything but one-cell characters is still laid out by Textual as before. `digital_rain` and six cards with the same per-cell loop (`sound_bars`, `raindrops_pond`, `spotlight_reveal`, `maze_generator`, `ant_colony`, `zen_garden`) now call the helper.

Median UI-thread CPU per frame in ms (`time.thread_time`; old and new code run at the same time on a Mac at load 120):

| Card | Interval | 100x32 before | after | 235x60 before | after |
|---|---|---|---|---|---|
| digital_rain | 50 | 99.4 | 7.3 | 502.7 | 24.0 |
| sound_bars | 50 | 223.1 | 7.0 | 445.2 | 15.3 |
| raindrops_pond | 50 | 101.3 | 2.7 | 520.8 | 5.9 |
| spotlight_reveal | 50 | 89.4 | 2.1 | 203.1 | 3.5 |
| maze_generator | 10 | 73.4 | 6.7 | 73.9 | 6.8 |
| data_stream | 20 | 44.7 | 9.6 | 248.2 | 55.3 |
| doom_fire | 50 | 54.1 | 14.2 | 211.4 | 48.1 |
| binary_matrix | 50 | 48.2 | 9.2 | 125.0 | 23.4 |
| zen_garden | 50 | 31.3 | 9.6 | 133.6 | 42.7 |

CPU time still rises with machine load: `digital_rain` at 235x60 read 24.0 ms in this run and 43.3 ms in an earlier, busier one. `zen_garden` was measured later, at load above 125.

All 68 pool cards were measured. By median, no card is over its interval at 100x32 any more. At 235x60:

- `data_stream` is still over (55 to 63 of 20 ms).
- `doom_fire` (48 to 56 of 50 ms), `zen_garden` (43 to 46 of 50 ms, with single frames up to 71) and `dwarf_fortress` (75 of 80 ms) are at the limit.
- Of these only `zen_garden` is in the shipped `active_cards`. It draws sand with `～`, which is two cells wide, so its rows overflow and every frame takes Textual's slower layout. A one-cell character would fix that but would change the look, so it was left. For the same reason it is not in the cost test.

Look: painted cells were compared for every pool card at 100x32, 235x60 and 50x16 with the same seed and clock. `digital_rain` and 61 others are identical. Three differ because the old encoding was wrong next to a backslash: `spotlight_reveal` printed raw markup such as `[/rgb(30,30,30) on black]` and now draws its art, and backslashes in `train_journey` and `deep_dream` now have the colour the card asked for. `chaotic_typewriter` raised `MarkupError` before and after this change; TASK-50183 fixes it.

`Tests/Utils/test_startup_polish_regressions.py` no longer requires `maze_generator` and `digital_rain` to import the bracket-escape constant, because they no longer escape anything. Three tests in `Tests/Widgets/test_splash_screen_fixes.py`, a file this change edits, already failed on `dev`: the focus test was out of date and is corrected, and two describe a separate bug (TASK-50183) and were marked as strict expected failures until TASK-50183 fixed them. The new tests are in `Tests/Widgets/test_splash_card_frame_contract.py`. They fail when the shared-style paint is removed and when the old cards are put back.

A last review found that the one-cell check compared row totals, so a tab (no cells) and a wide character (two cells) in one row of custom card text cancelled out and the raw tab was painted. A joined emoji split between two styles could also lose the last character of its row. The check now looks at each character. Over 8,000 random grids the frame paints the same characters and colours as `Content`; the row-total check differed on 72 of them.
<!-- SECTION:NOTES:END -->
