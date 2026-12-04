---
id: TASK-44595
title: Reconcile the dark and light pattern-gallery baselines with the current form
  layout
status: Done
created_date: 2026-12-02 18:30
priority: low
references:
- tldw_chatbook/Widgets/pattern_gallery.py
- tldw_chatbook/css/core/_variables.tcss
- Tests/UI/test_pattern_gallery_snapshots.py
assignee:
- '@codex'
updated_date: 2026-12-02 19:56
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding UX-09 on b2ecb269f0b01355e40ff65c99afedf8fa561491.

Render the gallery at its checked-in size of 120 × 360 and compare it with either theme fixture. Both reference checks are red. They no longer distinguish a new unintended geometry change from an existing baseline mismatch.

Reached through The design-system gallery is launched through the command palette; its two checked-in reference renderings are compared by the mounted dark/light snapshot tests under ADR-161.. Affected code is PatternGalleryScreen.compose and test_pattern_gallery_snapshots._normalize / test_gallery_snapshot.

Evidence (requiring investigation). Both focused snapshot tests failed. An independent render to a scratch directory still differed after replacing exporter-generated terminal IDs. For both themes, the tracked SVG contained 1,432 text elements and the current render 1,420. The Save and Reset labels moved from y=1215.6 to y=1166.8 at the same x. All eleven separately regenerated bundle/split outputs matched their tracked CSS inputs.

Smallest improvement. Trace the form row and button geometry to the intended component pattern. If the movement violates the documented alignment, fix the layout. If it matches the design decision, regenerate both baselines after checking the actual gallery at a normal size.

Related work. Checked pattern gallery snapshots, stale/differing fixture geometry, and existing tasks referencing the tests. TASK-32908 covers broader gate scope and timeouts. Done TASK-32596.4 introduced these reference snapshots; completed TASK-32821 addresses prior action-row alignment.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A side-by-side geometry check attributes the changed Save/Reset position and confirms the approved layout in both themes.
- [x] #2 The two checked-in gallery snapshot tests pass on that approved layout and still fail when its spacing is deliberately altered.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Trace the two-row movement to the form sizing decision, inspect the rendered row at normal widths, and verify both SVG fixtures against a deliberate spacing change.

ADR required: no
ADR path: N/A
Reason: Use the form layout already approved under ADR-161.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
TASK-33003.1 retired the global three-row CollapsibleTitle. At 80 and 120 columns in both themes, restoring that height moved Save and Reset down exactly two rows without changing x. Their SVG label y moved from 1166.8 to the former 1215.6. Both fixtures now capture the one-row title. The 18 gallery, layout and token checks passed and both snapshot tests rejected that deliberate spacing change. Existing ADR-161 applies.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
