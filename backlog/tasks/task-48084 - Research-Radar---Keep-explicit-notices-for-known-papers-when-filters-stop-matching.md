---
id: TASK-48084
title: Research Radar - Keep explicit notices for known papers when filters stop matching
status: Done
created_date: 2026-12-20 23:27
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_history.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A returned OpenAlex retraction disappeared when the updated title lost a required term. A completed check left the earlier paper without a warning.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48084)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A returned explicit retraction or linked correction with an unambiguous in-scope target remains visible for that known paper even if the updated text no longer matches discovery filters.
- [x] #2 Replayed notices remain unique and affect Read, report verification and current review eligibility. No unrelated excluded work is added or sent for analysis.
- [x] #3 Regression cases cover removed terms, exclusions, ambiguous identifiers, an unknown record and the same paper in separate watches. No additional external lookup is required.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Resolve returned explicit notices against unambiguous source-local targets before discarding excluded results. Verify isolation, replay and downstream warnings.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_collection.py and radar_history.py retain explicit notices for known targets within the affected watch without importing filtered papers. Replays use the existing event key. An OpenAlex alias can identify a DOI-less retraction. The final audit regression tests cover unknown and conflicting identities, multiple watches, Read history, evidence eligibility and reopened reports.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-first-five-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
