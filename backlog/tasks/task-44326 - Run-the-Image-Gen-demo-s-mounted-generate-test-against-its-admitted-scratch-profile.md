---
id: TASK-44326
title: Run the Image Gen demo’s mounted generate test against its admitted scratch
  profile
status: Done
created_date: 2026-12-02 17:27
priority: low
references:
- Tests/Image_Generation/test_demo_screen.py
- Tests/conftest.py
- tldw_chatbook/UI/Screens/image_gen_demo_screen.py
updated_date: 2026-12-02 19:51
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding MED-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Run the standalone canonical Tests/Image_Generation/test_demo_screen.py node under the ordinary test bootstrap. The image demo smoke test fails before its assertions for catalog selection, Generate and rendered output. Its sole test passes when permitted to use the profile selected during collection.

Reached through Focused pytest → real Textual host pushes the palette’s ImageGenDemoScreen → shared footer reads guarded config before the screen test can exercise Generate.. Affected code is test_demo_screen_lists_backends_and_generates; isolate_test_environment; AppFooterStatus._build_tamagotchi.

Evidence (measured). mediaextras-demo-isolated.log and mediaextras-demo-file.log both fail with RecoveryRequired(raw_source_selection_changed) at the footer’s get_cli_setting read. The same unchanged test in a fresh process, with one external collection hook adding the existing bootstrap_profile marker, passes in 1.39s (mediaextras-demo-admitted.log). Thirty-five neighboring provider/character tests passed in the mixed run.

Smallest improvement. Apply the already-supported bootstrap-profile test admission to this mounting smoke test or preserve an equivalent isolated config selection through the real shared footer.

Related work. Searched active and archive task bodies for this exact test/file, the demo, and raw_source_selection_changed. Completed TASK-33370 and TASK-38111 fixed enumerated suites; neither lists this demo test. TASK-35781 is scoped to four named Console character UI files. TASK-36698 covers stale demo worker results. TASK-26974 lists the file only for formatting.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The unmodified standalone pytest invocation on Tests/Image_Generation/test_demo_screen.py reaches the test’s Generate and output assertions and passes.
- [x] #2 The test uses a retained scratch profile, exercises the real footer and does not read the user profile.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. Run the mounted generation smoke test in the existing admitted scratch-profile fixture, with the real footer.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The installed demo mounts the real footer using the isolated bootstrap_profile fixture. Its standalone pytest invocation now reaches Generate and verifies the result in 1 passing test.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
