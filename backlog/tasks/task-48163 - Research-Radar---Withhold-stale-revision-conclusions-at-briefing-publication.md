---
id: TASK-48163
title: Research Radar - Withhold stale revision conclusions at briefing publication
status: Done
created_date: 2026-12-21 17:09
labels:
- research-radar
- watchlists
- radar-closure-audit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/radar_history.py
- tldw_chatbook/Subscriptions/briefing_service.py
assignee:
- '@codex'
updated_date: 2026-12-21 17:37
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A revision-only briefing sent an updated abstract to the model. The same provider replaced that abstract again during generation. The report still published the earlier conclusion because the change item’s generic reader text stayed the same.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48163)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Publication detects a substantive same-version change to the supplying evidence while a revision briefing is in flight and withholds the generated conclusions with a visible reason.
- [x] #2 Every selected source behind a grouped revision is checked. A later update remains eligible for the next digest and other lists keep independent coverage.
- [x] #3 Regression tests cover a second revision during generation, a change on a merged source only, unchanged replay and harmless metadata cleanup. The unchanged cases retain the narrative.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reproduce a second update during single and grouped generation. Check the supplying record’s revision receipts in the existing publication transaction. Verify latest evidence, cleanup, per-list eligibility and model output.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The existing radar_history.notices_for query now follows each supplying record to its latest substantive revision in run order. Briefing publication uses this result for every selected item. test_radar_closure.py covers a merged source changing in flight, independent lists, replay and metadata cleanup. The original single-source audit probe also withheld the stale conclusion.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#implementation-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
