---
id: TASK-48131
title: Research Radar - Resolve saved report passages by original job
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/420-radar-reviewed-evidence.md
- tldw_chatbook/Subscriptions/radar_briefing.py
- tldw_chatbook/Subscriptions/radar_analysis.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A later successful card from a different model makes a previous report say verification unavailable even when its exact retained job, text and permissions are unchanged.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48131)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A saved reference resolves against its own retained job and span while the source, evidence and access are still valid. A later model result cannot mask or replace it.
- [x] #2 Removed membership, deleted input, changed version, invalid legacy results and editorial warnings still withhold unsafe evidence in reopened reports and exports.
- [x] #3 Tests generate two cards on unchanged text through different routes, reopen both reports after restart, and verify both a positive lookup and subsequent loss of access.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-420](../decisions/420-radar-reviewed-evidence.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Reopen two reports on the same input across routes. Use the retained job key with existing evidence, span and access checks for reports and export.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Shared verification in radar_analysis.py now resolves a saved item and job pair for radar_briefing.py. New selections still use the latest valid card. Batched reports and export tests cover two routes after restart, lost membership, version changes and malformed results while retaining existing source and editorial checks.

[ADR-420](../decisions/420-radar-reviewed-evidence.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48129-through-48133).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
