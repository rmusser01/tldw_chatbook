---
id: TASK-44237
title: Restore the World Map splash animation after the module move
status: Done
created_date: 2026-12-02 17:11
priority: low
references:
- tldw_chatbook/UI/Splash_Screens/gaming/world_map.py
- tldw_chatbook/Widgets/splash_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SPL-01 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Select the World Map card at 80×24 or 60×18. The selected animation stops or stays blank during the startup/preview interval.

Reached through Configured splash or Settings preview → SplashScreen._render_animation_frame → registry effect update → Static.update. Affected code is WorldMapEffect.update at world_map.py:27.

Evidence (measured). The first real update at both sizes raised AttributeError. BaseEffect does not retain the width/height arguments that WorldMapEffect reads.

Smallest improvement. Restore dimension initialization in the active module and exercise it via the registry.

Related work. Regression of completed TASK-34861, which explicitly describes this fix under the old Utils path. Also overlaps open umbrella TASK-31001.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At both sizes the active World Map card produces a first frame and subsequent frames parse in Textual.
- [x] #2 The regression test imports the production registry and covers the first update.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. This restores the established splash effect/plugin contracts. Exercise registered cards with a deterministic clock and random sequence at 80×24 and 60×18. Repair frame delivery and safe Textual markup for the affected styles and literal grid symbols. Verify the full seven-second intervals and mounted playback.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The World Map card uses the selected viewport, bounds its geographic drawing, and advances through distinct frames. Two viewport presets each rendered 140 consecutive Textual frames and the mounted gallery suite passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
