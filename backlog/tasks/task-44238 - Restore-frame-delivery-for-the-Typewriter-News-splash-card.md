---
id: TASK-44238
title: Restore frame delivery for the Typewriter News splash card
status: Done
created_date: 2026-12-02 17:12
priority: low
references:
- tldw_chatbook/UI/Splash_Screens/tech/typewriter_news.py
- tldw_chatbook/Widgets/splash_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SPL-02 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Select Typewriter News at either measured size. The selected animation stops or stays blank during the startup/preview interval.

Reached through Configured splash or Settings preview → SplashScreen._render_animation_frame → registry effect update → Static.update. Affected code is TypewriterNewsEffect.update and render.

Evidence (measured). Across 25 updates per size at simulated 50 ms intervals, update returned no text. Rendering exists in a method the driver never calls.

Smallest improvement. Return the rendered frame from the production update path and cover the configured card.

Related work. Regression of completed TASK-34861, which explicitly repaired the omitted return in the old module. Also overlaps open umbrella TASK-31001.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The active registry returns parseable text for this card at 80×24 and 60×18.
- [x] #2 Advancing its clock shows a visible change while the title and article type in.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. This restores the established splash effect/plugin contracts. Exercise registered cards with a deterministic clock and random sequence at 80×24 and 60×18. Repair frame delivery and safe Textual markup for the affected styles and literal grid symbols. Verify the full seven-second intervals and mounted playback.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Typewriter News retains its dimensions and returns the time-based typed frame. The full seven-second preset advances at both viewport sizes and the mounted gallery renders it.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
