---
id: TASK-50719
title: Show the real percentage on the start-up splash progress bar
status: Done
assignee: []
created_date: '2026-12-26 19:51'
labels:
  - splash
  - bugfix
dependencies: []
priority: low
---

## Description

The start-up splash progress bar never passes 1%. The app reports its progress as fractions (0.5, 1.0), and the bar reads them out of 100. TASK-34861 is marked Done and its notes say this was fixed, but the fix is not in the code on dev.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The bar shows the percentage of every fraction `app.py` passes to `update_progress`
- [x] #2 Splash cards that read the splash progress still receive a fraction from 0.0 to 1.0
- [x] #3 A test that failed before the fix covers the displayed percentages
- [x] #4 The bar is drawn in the success color, and no focus outline shows around it
<!-- AC:END -->

## Implementation Plan

1. Check every caller of update_progress and every card that reads progress
2. Settle on one unit and scale in one place
3. Cover the displayed percentages with a test that fails first
4. Rebase onto TASK-50873, which gave the bar its own rows, and keep only what that leaves open

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The bar now shows the percentage the app reports. The unit is a fraction from 0.0 to 1.0 everywhere, and nothing converts it: `SplashScreen` builds its bar with `total=1.0` instead of `total=100`.

- Fractions were already the unit of the `update_progress` calls in `app.py` and of `loading_bar`, the only card that reads `progress`. The bar's total and one docstring disagreed. The splash guide's listing multiplied by 100 and named an old widget id; both are corrected.
- TASK-34861 is Done and its notes claim that `update_progress` scales the fraction. That code was not on `dev`, and no test covered it.
- TASK-50873 depended on this task but reached `dev` first. It made the bar visible and cut the calls to the two that can be seen (0.5 and 1.0), so until this task lands the visible bar never passes 1%. This task's own layout change was dropped in favor of that one.
- Left open there and done here: the stylesheet's color rule set the bar's own color, which Textual does not paint from, so the bar stayed blue until it was full; the rule now names the painted part. The app-wide focus outline showed in the rows the display gave up, so the splash turns it off.
- Tests: `test_progress_bar_shows_the_percentage_of_each_startup_call` reads the displayed percentage, and `test_the_progress_bar_and_its_text_are_drawn` now also checks the painted 50%, the color and the outline. Each new check failed before its fix.

Modified: `tldw_chatbook/Widgets/splash_screen.py`, `tldw_chatbook/css/features/_splash.tcss` (and the built `tldw_cli_modular.tcss`), `Tests/Widgets/test_splash_screen_fixes.py`, `Tests/Utils/test_startup_splash_policy.py`, `Docs/Development/SplashScreens/SPLASH_SCREEN_GUIDE.md`.
<!-- SECTION:NOTES:END -->
