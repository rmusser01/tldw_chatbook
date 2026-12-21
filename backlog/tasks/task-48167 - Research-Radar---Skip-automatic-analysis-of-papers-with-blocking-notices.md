---
id: TASK-48167
title: Research Radar - Skip automatic analysis of papers with blocking notices
status: Done
created_date: 2026-12-21 17:13
labels:
- research-radar
- watchlists
- radar-closure-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/radar_analysis.py
- tldw_chatbook/Subscriptions/radar_history.py
assignee:
- '@codex'
updated_date: 2026-12-21 18:13
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A paper was retracted after analysis was enabled but before the worker ran. The queue sent the abstract and counted a completion. The current card resolver immediately rejected the result. This can spend a limited model budget without producing usable evidence.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48167)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Automatic analysis skips inputs already disqualified by editorial or supersession checks. A notice arriving after admission but before dispatch prevents the request and leaves no unsent charge.
- [x] #2 A blocked paper neither starves healthy work nor appears as a successful new card. Historical records and notices remain inspectable and any later eligible revision keeps its normal consent requirements.
- [x] #3 Recording-model tests exercise retraction, correction, supersession, an unchanged eligible input and a notice arriving after dispatch. Actual requests remain accounted for and stale results stay unavailable as current claims.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise the existing lease and accounting flow with notices at admission, before dispatch and after dispatch. Reuse the current notice resolver to skip blocked work and protect eligible jobs, paid history and revision consent.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
radar_analysis.py uses the shared notice resolver for batched admission, reservations, the last pre-dispatch check and completion. Blocked items yield to eligible papers. Unsent requests release their budget and attempt. Sent requests retain accounting without publishing stale cards. test_radar_closure_recovery.py covers correction, retraction, supersession, consent and timing. The Watchlists guide documents the billing behavior.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#recovery-and-analysis-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
