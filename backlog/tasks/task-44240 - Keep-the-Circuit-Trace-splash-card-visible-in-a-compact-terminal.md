---
id: TASK-44240
title: Keep the Circuit Trace splash card visible in a compact terminal
status: Done
created_date: 2026-12-02 17:13
priority: low
references:
- tldw_chatbook/UI/Splash_Screens/tech/circuit_trace.py
- tldw_chatbook/Widgets/splash_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:42
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SPL-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Start Circuit Trace in a 60×18 terminal. The selected animation stops or stays blank during the startup/preview interval.

Reached through Configured splash or Settings preview → SplashScreen._render_animation_frame → registry effect update → Static.update. Affected code is CircuitTraceEffect.update at circuit_trace.py:128.

Evidence (measured). The configured card raised IndexError on its first compact frame while drawing a horizontal circuit segment. The 80×24 control emitted 25 parseable frames.

Smallest improvement. Clip the affected drawing coordinates to the allocated grid.

Related work. Searched preset, class, path and compact splash tasks. TASK-31001 covers other named cards.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The first and subsequent frames of this preset render at 60×18 without activating static fallback.
- [x] #2 Rendering at 80×24 continues to show the effect.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. This restores the established splash effect/plugin contracts. Exercise the actual card at 60×18 and 80×24. Clip drawing to the allocated grid while preserving the full-size composition, then run the configured playback frames through Textual.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Circuit Trace clips both drawing coordinates. The registered card produced visible frames of exactly 60×18 and 80×24 at six phases through seven seconds.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
