---
id: TASK-48133
title: Research Radar - Avoid repeated validation of collected publications
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-1
priority: low
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:34
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A single accepted OpenAlex row is converted to a validated publication three times on the normal saved-watch path. The same validation is repeated inside the write transaction.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48133)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A normal saved check constructs each validated publication once and reuses the same immutable evidence through persistence. Preview and collection continue to agree on malformed records.
- [x] #2 Preserve validation at untrusted input boundaries, whole-page rejection, frozen-window checks and the final authorization and revision checks. No raw provider payloads are added to cursors.
- [x] #3 Instrument valid and invalid adapter rows, multi-page collection and a changed profile during fetch. Record before and after validation counts and confirm identical receipts for valid data.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Instrument the real dated adapter path. Reuse frozen validated publications for the current page and bounds, keeping independent checks for untrusted input and commit authority.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Bound frozen dated rows and validated publications in Research_Interop/radar.py. radar_collection.py reuses them after page, continuation and authorization checks. radar_history.py accepts the immutable date-part sequences. A real adapter with recorded transport went from three publication constructions to one per accepted row. Replaced input, malformed DOI or link and profile changes remain blocked.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48129-through-48133).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
