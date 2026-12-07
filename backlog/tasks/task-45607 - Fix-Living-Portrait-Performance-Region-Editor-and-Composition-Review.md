---
id: TASK-45607
title: "Fix Living Portrait Performance, Region Editor, and Composition Review"
status: Done
assignee:
  - '@antigravity'
created_date: '2026-12-06 21:56'
updated_date: '2026-12-07 00:34'
priority: high
parent_task_id: TASK-45600
labels:
  - roleplay
  - portrait
  - ux
  - accessibility
dependencies:
  - TASK-45601
  - TASK-45603
documentation:
  - Docs/QA/roleplay-ux-review-2026-12-06.md
  - backlog/decisions/242-console-radio-portrait-performance.md
  - backlog/decisions/243-source-bound-portrait-compositing.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Fix off-screen modal footers, inverted task flow, mouse-only coordinate entry with destructive mid-keystroke wipes, unclamped 1px pan, and visual-verb confusion across the Living Portrait studios (RP-16).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 PortraitRegionEditor (Save regions / Cancel) and PortraitCompositionReview (Close) dock their action bars outside their scroll bodies so footer buttons stay visible across 72x24 through 220x50.
- [x] #2 PortraitPerformanceEditor replaces free-text expression Input with a Select of saved expressions (with custom fallback), reorders controls linearly (Source & Regions -> Generate/Import -> Preview & Speech -> Review & Apply), aligns Save/Apply copy, replaces raw character_id with character name, and adds disabled-reason tooltips to all gated buttons.
- [x] #3 PortraitRegionEditor debounces coordinate edits without wiping boxes mid-typing, replaces per-field VerticalScroll with Vertical, displays per-region status pills and specific validation messages, adds keyboard arrow/Shift-arrow nudge + starter regions preset, and declares SAFE_MODAL_CONTENT.
- [x] #4 PortraitCompositionReview guards arrow/hjkl pan on canvas focus, adds 10px fast-pan (Shift+arrows / H/J/K/L), clamps pan upper bounds to real max_x/max_y, disables Pan X/Y in overview mode, and humanizes blink_* role labels and crop readouts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: N/A (implements ADR-242 and ADR-243)
Reason: Studio ergonomics and modal layout fixes preserving storage/composition contracts.

1. Dock modal footers on PortraitRegionEditor and PortraitCompositionReview.
2. Upgrade PortraitPerformanceEditor expression selector, step ordering, copy/ID hygiene, and disabled tooltips.
3. Add debounced coordinate handling, per-region status pills, specific validation messages, keyboard nudge/starter boxes, and Vertical field containers to PortraitRegionEditor.
4. Guard canvas focus, add 10px fast-pan, clamp pan bounds, disable overview Pan inputs, and humanize labels in PortraitCompositionReview.
5. Verify with portrait performance, region editor, and composition review tests.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
- Docked Save regions/Cancel on PortraitRegionEditor and Close on PortraitCompositionReview outside their scroll bodies so modal footers stay on-screen across 72x24 through 220x50 (RP-16).
- Upgraded PortraitPerformanceEditor with saved-expressions Select + custom fallback, linear task flow (Source & Regions -> Generate/Import -> Preview & Speech -> Review & Apply), aligned Save/Apply copy, display-name generation prompt, F-037 disabled tooltips on all gated buttons, and has_unsaved_draft()/is_dirty() tracking (RP-16).
- Upgraded PortraitRegionEditor with debounced non-destructive coordinate edits, Vertical field containers, per-region status pills, specific validation messages, keyboard arrow/Shift-arrow nudge, Starter boxes preset, and SAFE_MODAL_CONTENT (RP-16).
- Upgraded PortraitCompositionReview with canvas-focus pan guard, 10px fast-pan, clamped pan bounds, disabled overview Pan X/Y, and humanized blink/crop labels (RP-16).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
