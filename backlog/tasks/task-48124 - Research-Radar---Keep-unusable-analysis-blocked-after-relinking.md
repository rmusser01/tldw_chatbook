---
id: TASK-48124
title: Research Radar - Keep unusable analysis blocked after relinking
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-2
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/419-radar-evidence-revisions.md
- tldw_chatbook/Subscriptions/watchlist_bundle_service.py
- tldw_chatbook/Subscriptions/radar_analysis.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Removing the last list changes an unusable result into cancelled work. After relinking, resuming and enabling the same route, the unchanged paper can be sent again without the explicit Retry action.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48124)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Relinking, resuming and enabling the same model keep a malformed response visibly unusable until explicit retry. An unattempted cancellation can still recover normally.
- [x] #2 Every sent attempt stays charged. Explicit retry respects the remaining attempts, current route, permissions, lease and daily budgets.
- [x] #3 Recording-model tests cover single removal, batch removal, list deletion, a surviving membership, restart and repeated relinking at the attempt limit.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reproduce unintended dispatch across membership changes with recording providers. Preserve terminal unusable rows on detachment and verify activation, reservations and retries after restart.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Preserved unusable jobs when the final list membership is revoked in watchlist_bundle_service.py. The existing queue still applies route, policy, lease, attempt and budget checks. test_radar_reaudit.py records sends and usage across removal, restart, reattachment and explicit retries, including unsent work.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48124-through-48128).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
