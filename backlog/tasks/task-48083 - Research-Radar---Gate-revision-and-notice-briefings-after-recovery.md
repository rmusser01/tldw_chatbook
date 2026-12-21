---
id: TASK-48083
title: Research Radar - Gate revision and notice briefings after recovery
status: Done
created_date: 2026-12-20 23:26
labels:
- research-radar
- watchlists
- radar-final-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/420-radar-reviewed-evidence.md
- tldw_chatbook/Subscriptions/briefing_service.py
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/radar_execution.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:04
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A revision-only selection reached the chat callable without entering Radar recovery admission. Permission to send must cover every Radar event, even when the original paper has already been consumed.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48083)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Denied or partially approved recovery sends no model request for revision-only, notice-only, curated or mixed Radar selections. Both current reviews restore the normal send path.
- [x] #2 Denied publication preserves pending events and list watermarks. Approved reports retain event origin, research labeling and applicable editorial warnings.
- [x] #3 Disposable restore tests exercise real activation state, including a previously briefed paper and a subsequent event. Ordinary feed-only briefings remain independent.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise the restored activation ledger with event-only and mixed selections. Gate all source-owned Radar items through existing invocation and retain event origin and watermark semantics.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Briefing selection and Radar ownership now share the existing SubscriptionsDB read snapshot. briefing_service.py and radar_briefing.py admit every source-owned event through radar_execution, retain event origins and leave denied selections pending. test_activation_radar.py exercises real restoration, both approvals, revision and notice queues, mixed lists and ordinary feeds. test_radar_final_audit.py also removes a profile between selection and annotation.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-first-five-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
