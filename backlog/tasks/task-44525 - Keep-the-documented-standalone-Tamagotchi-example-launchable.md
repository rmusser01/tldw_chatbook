---
id: TASK-44525
title: Keep the documented standalone Tamagotchi example launchable
status: Done
created_date: 2026-12-02 18:20
priority: low
references:
- tldw_chatbook/Widgets/Tamagotchi/examples/simple_tamagotchi.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-06 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Execute the shipped simple_tamagotchi.py directly with the repository environment. Python stops before the first screen, so the documented example cannot demonstrate the widget or its keyboard actions.

Reached through The example’s module docstring instructs developers to run the file directly. Its __main__ entry calls main and launches the Textual application.. Affected code is simple_tamagotchi module bootstrap (lines 16–25), SimpleTamagotchiApp and main.

Evidence (measured). From the audit worktree, PYTHONPATH=. python tldw_chatbook/Widgets/Tamagotchi/examples/simple_tamagotchi.py exited 1 at line 21 with ModuleNotFoundError: No module named 'Tamagotchi'. The import is top-level after sys.path points at tldw_chatbook. The canonical package is tldw_chatbook.Widgets.Tamagotchi.

Smallest improvement. Import the public widget and event classes through their canonical package and keep the documented launch command valid in an installed or editable checkout.

Related work. Searched for simple_tamagotchi, the example/demo, its import error and the widget package. Existing production pet and footer tasks cover different entry points.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The documented direct launch reaches the Textual demo from the repository environment with no special import path.
- [x] #2 A bounded headless test imports the demo, mounts its pet and exercises one advertised interaction.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Run the documented example directly in a fresh process and drive a pet action in the mounted app.

ADR required: no
ADR path: N/A
Reason: Update shipped examples and tests to use their current public widget APIs.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The documented direct source launch reached the demo in an isolated interpreter outside the repository without PYTHONPATH. The mounted main pet received the feed button and the resulting Pixel interaction updated the status.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
