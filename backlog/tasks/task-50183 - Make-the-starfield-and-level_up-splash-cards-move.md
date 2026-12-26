---
id: TASK-50183
title: Make the starfield and level_up splash cards move
status: To Do
assignee: []
created_date: '2026-12-26 18:20'
labels:
  - splash
dependencies: []
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Two splash cards look frozen when they start: the first ten frames of `starfield` and of `level_up` are identical. `starfield` first changes after about 0.8 s and then keeps its stars within about 8 cells of the centre, and `level_up` changes nothing until its hundredth frame. `starfield` is in the shipped `active_cards`. `Tests/Widgets/test_splash_screen_fixes.py` already describes the intended behaviour; both tests failed on `dev` and are marked as expected failures.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 `starfield` stars travel from the centre towards the edges of the screen
- [ ] #2 `level_up` shows visible progress before the first level-up
- [ ] #3 `test_starfield_stars_traverse_screen` and `test_level_up_xp_bar_changes_every_frame` pass without the expected-failure mark
<!-- AC:END -->
