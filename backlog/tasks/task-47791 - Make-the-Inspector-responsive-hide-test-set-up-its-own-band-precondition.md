---
id: TASK-47791
title: Make the Inspector responsive hide test set up its own band precondition
status: Done
created_date: 2026-12-18 21:29
labels:
- tests
- console
- flake
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
test_responsive_hide_and_reveal_hands_off_focus_without_losing_offset (Tests/UI/test_console_inspector_navigation.py) failed every macOS run made: 5/5 alone on dev 8be92076be and 55bb23c284, alone and in-file on dev 9408f19d0d. It needs the Inspector opened by the 118-128 column band so the resize to 129 hides it, but the band declines to open while the Context rail is open (TASK-23197), and Context starts open. The test then opened the rail by click, and a clicked-open rail stays open at 129. The test should establish that precondition itself.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The test closes the Context rail and waits for the band-opened Inspector before it exercises the 129/128 resize
- [x] #2 The test passes alone and in its file on macOS
- [x] #3 No product code changes
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Probe the auto-open decision at 128 columns (would_evict=True with Context open)
2. Close Context via _set_console_rail_preference(left_open=False) and wait for the band-opened rail
3. Run the node alone and the file in order
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Probe on dev 9408f19d0d: _should_open_standard_width_inspector returned False at 128 columns with left_open=True, console_auto_open_would_evict_context=True, explicit right_open=False. Fix: the test closes Context (the same _set_console_rail_preference(left_open=False) call Tests/UI/test_console_right_rail.py uses) and waits for the band-opened rail before _open_inspector. Results (macOS, 2026-12-18): the node alone 4/4 passed; the file in order 40 passed. Before the fix on dev: alone failed, file in order 1 failed 39 passed.

Open question, not chased: Linux CI passed the unchanged test (job 154904387176: #4261's version of this file, which adds one test, 41 passed). No platform branch exists in console_rail_state.py or chat_screen.py, and #4261 does not touch this test, so why Linux opened the band with Context at its default is unknown. The fix holds either way: it removes the dependence on whatever state made Linux pass.

Changed: Tests/UI/test_console_inspector_navigation.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
The responsive hide/reveal test now closes the Context rail and waits for the band to open the Inspector, so it no longer depends on starting state. It had failed on every macOS run made. Test-only change.
<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
