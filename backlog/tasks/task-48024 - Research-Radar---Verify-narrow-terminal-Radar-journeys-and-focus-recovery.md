---
id: TASK-48024
title: Research Radar - Verify narrow-terminal Radar journeys and focus recovery
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py
- tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py
- tldw_chatbook/UI/Watchlists_Modules/radar_explore.py
dependencies:
- TASK-47566
- TASK-47567
- TASK-47574
- TASK-47579
assignee:
- '@codex'
updated_date: 2026-12-20 23:11
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The current creation, identity, exploration and review pilots use widths of 100 to 120 columns. Standalone modal coverage does not prove the complete narrow-terminal journey with the application stylesheet.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48024) · Verification gap

- `tldw_chatbook/UI/Watchlists_Modules/radar_dialog.py` · lines 245–271
- `tldw_chatbook/UI/Watchlists_Modules/radar_review_dialog.py` · lines 25–82
- `tldw_chatbook/UI/Watchlists_Modules/radar_explore.py` · lines 42–91
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 At the supported narrow terminal size, use production styles and keyboard-only input to preview, save, inspect coverage, review evidence and return to the original selection.
- [x] #2 Assert that controls are reachable without clipping, Escape restores focus, refresh retains the selected paper, and navigating away cannot repaint another scope.
- [x] #3 Record the terminal sizes and results, fix any confirmed regressions and retain the mixed nonacademic list control.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Applies [ADR-042](../decisions/042-watchlists-reader-first-ia.md) to keep Feed Items reachable on explicit open, preserving automatic collapse and preferred layout.

Pilot keyboard journeys with production CSS at 80×24 and larger sizes. Check focus, selection and stale replies and correct reproduced defects.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Production-style keyboard tests in Tests/Watchlists/test_radar_dialog.py passed at 80×24 and 120×38 with RSS and Radar together. The toolbar now scrolls on focus. An explicit Feed Items open can temporarily narrow the reader under [ADR-042](../decisions/042-watchlists-reader-first-ia.md). radar_details.py discards replies after navigation. The pilots cover preview, save, coverage, original evidence, Escape, retained selection and a delayed reply.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-release.md) for offline evidence, server coordination and test boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
