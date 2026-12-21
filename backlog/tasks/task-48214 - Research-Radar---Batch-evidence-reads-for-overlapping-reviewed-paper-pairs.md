---
id: TASK-48214
title: Research Radar - Batch evidence reads for overlapping reviewed paper pairs
status: To Do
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
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Resolving the six pairs among four papers repeated six notice selections, six job lookups and twelve paper lookups inside one review.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48214)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Overlapping pairs reuse one evidence selection per source and bounded batch, with work proportional to distinct papers for card and notice reads.
- [ ] #2 Pair fingerprints, review states and ordering are preserved. Corrections between reads invalidate every affected pair and leave unrelated pairs available.
- [ ] #3 SQLite tracing covers zero, one and six pairs and a multi-source selection. Publication and note acceptance still independently revalidate evidence.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
