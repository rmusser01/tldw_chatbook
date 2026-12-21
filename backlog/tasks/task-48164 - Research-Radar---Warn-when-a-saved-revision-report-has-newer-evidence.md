---
id: TASK-48164
title: Research Radar - Warn when a saved revision report has newer evidence
status: Done
created_date: 2026-12-21 17:10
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
assignee:
- '@codex'
updated_date: 2026-12-21 17:37
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reports flag an outdated discovery when a later abstract arrives. A report citing the intermediate change item for that same paper opens without a warning. Exports use the same report resolver.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#task-48164)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 After an A to B to C abstract sequence, opening a report citing B identifies its affected selection and warns that newer evidence exists, including after restart and on Markdown export.
- [x] #2 An unchanged latest revision has no false warning. An earlier receipt, harmless link change or unrelated paper cannot invalidate it. Grouped selections retain source-specific attribution.
- [x] #3 Tests distinguish discovery and revision links and verify that reopening and exporting preserve the original stored report body, current access checks and editorial warnings.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Use the same source-bound receipt ordering for saved revision links. Exercise A to B to C across restart and export with grouped reports, earlier receipts, metadata cleanup and editorial controls.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Reports and Markdown export use the same revised-evidence warning from radar_history.py. No new passage storage or export path was needed. test_radar_closure.py verifies restart, source-specific attribution, unchanged stored bodies, latest evidence and retraction handling.

[ADR-419](../decisions/419-radar-evidence-revisions.md) and [verification record](../../Docs/superpowers/qa/2026-12-21-research-radar-closure-audit.md#implementation-verification).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
