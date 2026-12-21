---
id: TASK-48009
title: Research Radar - Isolate malformed provider metadata from healthy pages
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Research_Interop/radar.py
dependencies:
- TASK-47565
- TASK-47570
assignee:
- '@codex'
updated_date: 2026-12-20 21:49
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A scripted OpenAlex record with a list-valued abstract and a valid arXiv sibling produced a failed run with zero reader items. Identity validation alone did not protect the shared transaction.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48009) · Reproduced

- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 142–184,251–292,319–340
- `tldw_chatbook/Research_Interop/radar.py` · lines 137–155
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Invalid types in title, abstract, author, date or notice data are caught before persisting provider pages and produce a bounded provider-specific reason.
- [x] #2 A healthy sibling commits its items and cursor. The defective provider keeps its prior bound and can be retried independently.
- [x] #3 Tests distinguish malformed payloads from genuine database faults, which still roll back the affected transaction. Private payloads never enter diagnostics.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Exercise malformed fields and healthy siblings. Validate metadata before collection commits and verify retry and database rollback behavior.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Research_Interop validates provider input and normalized metadata before radar_collection writes. Defective pages receive bounded reasons. Healthy providers commit separately from invalid data while SQLite errors still abort the entire transaction. Added parameterized adapter, isolation, privacy and retry cases alongside the existing database rollback regression.

[ADR-418](../decisions/418-research-radar-source-ownership.md) applies. Updated Docs/Architecture/subscriptions-watchlists.md and Docs/User_Guide/watchlists.md. Verification included Tests/Subscriptions/test_radar_audit.py, 275 passing targeted tests, Ruff lint and formatting, and git diff --check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
