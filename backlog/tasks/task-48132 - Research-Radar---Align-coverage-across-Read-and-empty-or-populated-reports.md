---
id: TASK-48132
title: Research Radar - Align coverage across Read and empty or populated reports
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-1
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_briefing.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Coverage is calculated separately for the reader and empty reports. When one expected cursor is missing, Read and a populated report can omit a gap that an empty report identifies.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48132)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 All three surfaces account for every configured provider and agree on unchecked, incomplete, late and conflicting coverage. No missing receipt implies complete coverage.
- [x] #2 Retain provider-specific detail and safe run references in empty reports. Preserve ordinary feed behavior and avoid exposing private query text in diagnostics.
- [x] #3 Exercise a partially restored profile, an absent check time, an invalid cursor, a valid quiet provider and recovery after the missing lane completes. Compare the three views at one clock instant.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Exercise missing and corrupt progress with a fixed clock. Derive Read, populated and empty coverage from one configured-provider assessment with safe diagnostics.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Consolidated configured-provider coverage in radar_collection.py and used the same assessment for Read and radar_briefing.py. Empty and populated reports include safe provider states and local run references. Tests cover a deleted receipt, successful recovery, quiet results, missing check time, corrupt data and identifier conflicts.

[ADR-418](../decisions/418-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48129-through-48133).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
