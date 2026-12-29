---
id: TASK-50873
title: Fill the start-up splash progress bar while the splash is on screen
status: Done
assignee: []
created_date: '2026-12-26 21:34'
labels:
  - splash
  - bugfix
dependencies:
  - TASK-50719
priority: low
---

## Description

The start-up splash progress bar tells the user nothing. The bar and its text are laid out behind the skip hint and below the screen, so they only flash up while the splash closes. And the app reports progress before the first frame is drawn and again after the splash is gone, so the value never moves. While the splash plays the app does load the code of the first screen, and the bar should show when that is finished.

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The bar and its text can be seen for as long as the splash is on screen
- [x] #2 The bar moves while the splash is on screen and reaches 100% when the first screen's code has loaded
- [x] #3 The bar does not claim 100% when that code could not be loaded
- [x] #4 No progress call remains that can never be seen
- [x] #5 Start-up and the splash take no longer than before
- [x] #6 Tests that failed before the fix cover this
<!-- AC:END -->

## Implementation Plan

1. Trace what runs while the splash is up, and where the bar is drawn
2. Write tests that fail first
3. Give the bar its own rows; report the loaded screen from the pre-import thread; delete the calls nobody can see
4. Watch the bar in the real app on a scratch profile

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
The start-up bar can now be seen, and it moves: 50% once the app itself is up, 100% when the first screen's module has loaded behind the splash.

- **Nobody ever saw the bar.** `#splash-display` was 100% high, so the bar was laid out under the docked skip hint and its text one row below the screen. They only flashed up while the splash was being removed. The display now takes the rest of the height (`1fr`). The bar's style rules also named an id that does not exist; they now match the widget and centre it.
- **Milestones.** `on_mount` is synchronous, so only its last call is drawn: the 0.3 call went. `_post_mount_setup` runs after the splash has closed: the 0.7 and 1.0 calls went. The one real piece of work behind the splash is the initial-screen pre-import (TASK-21110), so its thread posts the 100% when it ends, and only if the module really loaded. An import is one step, so there is no value in between. If the splash ends first, or the pre-import is off, the bar stays at 50%.
- **Effect size.** Effects ask for their size before the first layout and got the whole terminal height, so the new rows would have cut the foot off some cards. The fallback now leaves those rows out.
- **Depends on PR 4514 (TASK-50719)** for the number shown: without its `total=1.0` the bar reads these fractions out of 100.
- **Checked** in the real app on a scratch profile, with PR 4514's scale applied: at 150x45 (`default` card) 50%, then 100% 5.7 s later; at 235x52 (`spinner` card) 100% after 4.5 s. Both reached 100% before the 7 s splash closed, on a heavily loaded Mac.
- No wait was added to start-up or the splash. The size row of `app.py` went down to 5,746 (measured on dev e78891a8fa).

Modified: `tldw_chatbook/app.py`, `tldw_chatbook/Widgets/splash_screen.py`, `tldw_chatbook/css/features/_splash.tcss` (and the built bundle), the splash guide, the Settings user guide, the diagnostic inventory (three removed warnings), and tests in `Tests/UI/test_splash_initial_screen_preimport.py` and `Tests/Utils/test_startup_splash_policy.py`.
<!-- SECTION:NOTES:END -->
