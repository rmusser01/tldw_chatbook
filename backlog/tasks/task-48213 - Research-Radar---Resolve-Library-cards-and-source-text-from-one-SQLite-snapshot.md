---
id: TASK-48213
title: Research Radar - Resolve Library cards and source text from one SQLite snapshot
status: Done
created_date: 2026-12-21 18:35
labels:
- research-radar
- watchlists
- radar-integration-audit
- phase-3
priority: high
references:
- Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- tldw_chatbook/Subscriptions/radar_review.py
- tldw_chatbook/DB/Subscriptions_DB.py
assignee:
- '@codex'
updated_date: 2026-12-21 19:57
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A second connection replaced an abstract between card verification and the paper lookup. Library returned a quote from the old abstract beside the replacement text.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#task-48213)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Every returned paper binds card, notices, provider, version and displayed passage to one consistent read or is withheld.
- [x] #2 A fresh read after replacement, correction or deletion cannot reuse the old claim. Existing checks before display, pair decisions and note acceptance still run.
- [x] #3 A second SQLite connection commits a change during single and multi-paper reads. Tests verify coherent results and no read lock held across retrieval or user interaction.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Applies existing local execution, evidence and consent rules without changing the schema or provider boundary.

Interleave a second SQLite writer with single and multi-paper reads. Use the existing artifact snapshot while resolving papers and release it before retrieval. Exercise later changes, corrections, deletion, pair and note revalidation.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_review.papers_for now reads the full selection in the existing artifact read snapshot. Single and multi-paper tests interleave replacement, correction and deletion from another connection. Retrieval runs after the snapshot closes and a subsequent change invalidates the comparison. Existing review, pair and note checks remain in place. Updated the guide and Watchlists architecture.

[ADR-418](../decisions/418-research-radar-source-ownership.md) and [verification](../../Docs/superpowers/qa/2026-12-21-research-radar-integration-audit.md#verification-for-tasks-48211-through-48213).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
