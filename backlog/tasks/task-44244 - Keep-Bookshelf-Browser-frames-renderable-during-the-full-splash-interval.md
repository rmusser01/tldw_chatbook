---
id: TASK-44244
title: Keep Bookshelf Browser frames renderable during the full splash interval
status: Done
created_date: 2026-12-02 17:15
priority: low
references:
- tldw_chatbook/UI/Splash_Screens/environmental/bookshelf_browser.py
- tldw_chatbook/Widgets/splash_screen.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:41
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding SPL-10 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Select the configured Bookshelf Browser card and advance its clock through seven seconds at 50 ms intervals. The selected animation stops or stays blank during the startup/preview interval.

Reached through Configured splash or Settings preview → SplashScreen._render_animation_frame → registry effect update → Static.update. Affected code is bookshelf_browser registered update in environmental/bookshelf_browser.py.

Evidence (measured). At 80×24 and 60×18, random seed 134 and the active Textual markup parser accepted 54 frames, then rejected the next frame. A three-frame smoke test misses this phase.

Smallest improvement. Ensure the later phase escapes literal markup characters and produces balanced styles.

Related work. Searched class, effect, path and splash issues. TASK-31001 names five other cards. TASK-34861 sampled general motion and did not repair this later markup issue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The configured card emits parseable frames over its full seven-second animation at 80×24 and 60×18 with the reproducing seed.
- [x] #2 The later title or symbol phase remains visibly animated through the same renderer used by the splash driver.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no. ADR path: N/A. This restores the established splash effect/plugin contracts. Exercise registered cards with a deterministic clock and random sequence at 80×24 and 60×18. Repair frame delivery and safe Textual markup for the affected styles and literal grid symbols. Verify the full seven-second intervals and mounted playback.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Bookshelf Browser serializes compound styles and literal book-grid glyphs through the shared renderer. Textual parsed 140 consecutive frames at each viewport size, including the late title/subtitle and the mounted gallery.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
