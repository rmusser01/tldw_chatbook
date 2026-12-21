---
id: TASK-48093
title: Research Radar - Maintain shared Radar contract examples with tldw_server
status: Done
created_date: 2026-12-20 23:28
labels:
- research-radar
- watchlists
- radar-final-audit
- coordination
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/Subscriptions/radar_cards.py
- tldw_chatbook/Subscriptions/radar_ranking.py
assignee:
- '@codex'
updated_date: 2026-12-21 00:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The dedicated server Radar branch implements monitoring, evidence and delivery beyond the checkout cited in earlier reviews. Independent fixes have already produced different identity and page outcomes. A repeatable comparison will help both projects reuse existing work.

[Final audit evidence](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#task-48093)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A versioned comparison names the exact server revision, existing routes and fixtures, local owners and intentional differences in membership, baselines, privacy, ranking and delivery. Proposed features are distinguished from available endpoints.
- [x] #2 Offline examples cover DOI forms, repeated page identities and passage verification. Chatbook can check them alone and a documented optional comparison runs against an explicitly selected server checkout, reporting mismatches and missing capabilities.
- [x] #3 Evidence records expected differences and reuse guidance for server-backed work. No runtime server dependency, shared credentials, automatic fallback, separate remote scheduler or copied server storage is introduced.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-418](../decisions/418-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Pin server owners and routes in the audit. Add versioned offline contract examples and an opt-in checkout comparator. Run local and server checks and record differences.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added research_radar_contract_v1.json, test_radar_contract.py and scripts/compare_research_radar_contract.py. Documented owners, gated routes and intentional differences in the final audit. Compared all 19 cases against tldw_server 58c5dfc6344b371fec84745339685b35d8676d5a with six expected differences and zero mismatches. No server runtime or credentials were added.

[ADR-418](../decisions/418-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-final-audit.md#verification-after-the-remaining-seven-fixes).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
