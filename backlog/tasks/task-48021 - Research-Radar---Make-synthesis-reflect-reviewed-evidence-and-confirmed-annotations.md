---
id: TASK-48021
title: Research Radar - Make synthesis reflect reviewed evidence and confirmed annotations
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-3
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_review.py
- tldw_chatbook/Subscriptions/radar_synthesis.py
- tldw_chatbook/Subscriptions/radar_pairs.py
dependencies:
- TASK-47577
- TASK-47578
- TASK-47579
assignee:
- '@codex'
updated_date: 2026-12-20 23:09
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Comparing the same paper against different note and media excerpts yielded different comparison text but identical draft additions. The generator consumes paper fields and a generic question. It has no input for reviewed judgments or corpus-specific gaps.

[Phase 3 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48021) · Reproduced

- `tldw_chatbook/Subscriptions/radar_review.py` · lines 100–167
- `tldw_chatbook/Subscriptions/radar_synthesis.py` · lines 57–94,110–153
- `tldw_chatbook/Subscriptions/radar_pairs.py` · lines 110–161
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preview distinguishes cited findings, relevant human-confirmed annotations and hypotheses limited to selected evidence. Dismissed or superseded pairs never become confirmed conclusions.
- [x] #2 Contrasting reviewed corpora produce appropriately different gap assessments or an explicit insufficient-evidence result. Keep private excerpts transient and obtain explicit approval for derived text saved to the target.
- [x] #3 Replay, revocation, correction and concurrent note edits remain safe. A keyboard exercise verifies selective append and discard without automatic writes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Extends local evidence and execution safeguards under ADR-418.

Compare selected excerpts with cited findings, reuse current pair judgments and revalidate previewed additions. Exercise keyboard approval and stale drafts.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_review.py and radar_synthesis.py derive wording overlap from live selected excerpts and retain the original replay marker. Shared radar_pairs.py validation limits selectable annotations to confirmed current papers. Tests/Subscriptions/test_radar_review.py covers contrasting selections, invalidation, privacy, target conflicts, keyboard discard and selective append.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) extends [ADR-418](../decisions/418-research-radar-source-ownership.md). See the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-release.md) for offline evidence, server coordination and test boundaries.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
