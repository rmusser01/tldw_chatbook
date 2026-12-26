---
id: TASK-48128
title: Research Radar - Reject contradictory academic coverage dates
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/academic_providers.py
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
An OpenAlex record dated years outside a requested publication window was ingested and the full requested interval was marked complete. A provider ignoring a bound can therefore conceal missed work.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48128)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A record whose applicable date contradicts the frozen bounds cannot establish complete coverage in preview or collection. The affected provider offers an actionable retry while healthy siblings retain progress.
- [x] #2 Use the advertised basis for each adapter. A valid recent Crossref deposit of an old paper remains eligible. Explicitly disclose the handling of missing, partial or malformed dates.
- [x] #3 Fixtures exercise both boundaries, UTC conversions, contradictory and missing dates, mixed providers, retry after reopening and coverage shown in Runs and Reports.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Test UTC boundaries, missing dates and provider-specific contradictions. Apply one dated-page check in preview and collection. Exercise recovery, sibling progress and reporting and document date policy.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Validated inclusive UTC windows in Research_Interop/radar.py and reused the same dates for Runs in radar_collection.py. academic_providers.py preserves Crossref deposit precision. Regression tests exercise mixed providers, recovery, Reports, malformed values, partial ranges, UTC boundaries and old publications with recent deposits. Documented the reliance on provider filters when dates are missing.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48124-through-48128).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
