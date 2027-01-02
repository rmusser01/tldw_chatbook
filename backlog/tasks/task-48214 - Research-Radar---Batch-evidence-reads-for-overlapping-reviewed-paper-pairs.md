---
id: TASK-48214
title: Research Radar - Batch evidence reads for overlapping reviewed paper pairs
status: Done
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-3
priority: medium
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/Subscriptions/radar_pairs.py
- tldw_chatbook/Subscriptions/radar_review.py
assignee:
- '@codex'
updated_date: 2026-12-21 20:36
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolving the six pairs among four papers repeated six notice selections, six job lookups and twelve paper lookups inside one review.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48214)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Overlapping pairs reuse one evidence selection per source and bounded batch, with work proportional to distinct papers for card and notice reads.
- [x] #2 Pair fingerprints, review states and ordering are preserved. Corrections between reads invalidate every affected pair and leave unrelated pairs available.
- [x] #3 SQLite tracing covers zero, one and six pairs and a multi-source selection. Publication and note acceptance still independently revalidate evidence.
- [x] #4 A periodic pair or comparison recheck cannot swallow a user’s preview or note acceptance. Both actions validate fresh evidence, and repeated presses cannot submit a second write.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Applies existing local execution, evidence and consent rules without changing the schema or provider boundary.

Trace zero, single, overlapping, multi-source and oversized pair selections. Resolve distinct papers once per source and bounded batch in the existing snapshot, then verify unchanged judgments, order and correction handling. Rerun publication and note tests.
Reproduce the lost preview and acceptance actions seen during automatic validation. Let explicit review actions supersede the periodic check while keeping independent validation and duplicate-action protection.
<!-- SECTION:PLAN:END -->
## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_pairs.current_pairs groups distinct inputs by source within one snapshot, uses radar_review.paper_batch and shares the existing fingerprint and rendering logic. Interactive selections still require every paper. Tracing confirmed one card and one notice selection for six overlapping pairs, plus independent bounded batches across sources. Verified correction, missing evidence, publication and note behavior. Updated the Watchlists architecture. ReviewDialog now allows an explicit action to supersede a periodic check while protecting pending foreground writes. A gated keyboard test verifies fresh validation and one version increment across repeated presses.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48210-48214-and-48215).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
