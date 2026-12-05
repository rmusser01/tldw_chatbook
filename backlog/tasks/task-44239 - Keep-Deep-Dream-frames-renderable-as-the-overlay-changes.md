---
id: TASK-44239
title: Keep Deep Dream frames renderable as the overlay changes
status: Done
created_date: 2026-12-02 17:12
priority: low
references:
- tldw_chatbook/UI/Splash_Screens/psychedelic/deep_dream.py
- tldw_chatbook/UI/Splash_Screens/base_effect.py
- tldw_chatbook/Widgets/splash_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SPL-04 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Select Deep Dream and advance three 50 ms ticks using random seed 134. The selected animation stops or stays blank during the startup/preview interval.

Reached through Configured splash or Settings preview → SplashScreen._render_animation_frame → registry effect update → Static.update. Affected code is DeepDreamEffect.update and BaseEffect._grid_to_string.

Evidence (measured). The third generated frame raised Textual MarkupError at both tested sizes, after two successful frames. The production renderer passes the string to Static.update.

Smallest improvement. Encode styled grid cells safely for Textual, preserving literal brackets in the art.

Related work. TASK-31001 and TASK-31001.1 name other effects. Search for this preset and class uncovered no corresponding task.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All frames from the seeded three-frame reproducer parse and remain visible at both sizes.
- [x] #2 A frame containing a styled literal bracket preserves that character through Textual rendering.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. This restores the established splash effect/plugin contracts. Exercise registered cards with a deterministic clock and random sequence at 80×24 and 60×18. Repair frame delivery and safe Textual markup for the affected styles and literal grid symbols. Verify the full seven-second intervals and mounted playback.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shared grid rendering keeps styled look-alike markup and literal backslashes visible in Deep Dream. The preset passed 140 Textual frame parses at each viewport size and the mounted gallery.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
