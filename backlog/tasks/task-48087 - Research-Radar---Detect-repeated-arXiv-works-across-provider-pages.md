---
id: TASK-48087
title: Research Radar - Detect repeated arXiv works across provider pages
status: Done
created_date: 2026-12-20 23:30
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A frozen two-result window accepted v1 and v2 of one arXiv identifier on consecutive pages as complete. The server monitoring code already detects this form of overlap.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48087)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Repeating the same base arXiv work within or across pages of a frozen search cannot establish completeness, including after a saved continuation is reopened.
- [x] #2 An affected window keeps its last valid bound, reports a recoverable coverage problem and can complete after a clean retry. Genuine revisions in later windows retain distinct evidence.
- [x] #3 Offline cases cover modern and legacy IDs, a revision change across pages and two distinct works, with expected outcomes compared to the server monitoring fixtures.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Test modern and legacy page overlap and saved offsets. Compare base work identities within each window, preserving versioned observations and retry bounds.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Separated the arXiv paging key from versioned receipts in Research_Interop/radar.py and Subscriptions/radar_collection.py. Ambiguous old cursors and repeated base IDs preserve the last complete date and replay the frozen search. The recovery and contract tests cover legacy and modern IDs, distinct works and later revisions.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
