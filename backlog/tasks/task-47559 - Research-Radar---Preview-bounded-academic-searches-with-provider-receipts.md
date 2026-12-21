---
id: TASK-47559
title: Research Radar - Preview bounded academic searches with provider receipts
status: Done
assignee:
- '@codex'
created_date: 2026-12-20 17:11
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
updated_date: 2026-12-20 18:22
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let users judge coverage before scheduling a search. Preserve the existing deep-search contract and local execution policy.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A local preview shows effective queries and per-provider counts for arXiv and OpenAlex without creating items or calling an LLM.
- [x] #2 Fixtures distinguish complete empty, truncated, unsupported, failed and mixed outcomes and preserve duplicate provenance.
- [x] #3 Denied access performs no request. Existing search_papers callers retain their result shape and failure semantics.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Test receipts and policy denial. Add bounded local preview over existing adapters and verify unchanged interactive callers.

ADR required: yes
ADR path: backlog/decisions/418-research-radar-source-ownership.md
Reason: Provider and data ownership follow ADR-418.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented bounded arXiv and OpenAlex provider receipts in Research_Interop/radar.py and LocalResearchSearchService under ADR-418. Preview preserves provenance, checks policy before dispatch and rejects missing totals. Existing interactive callers retain their defaults. Verified with the academic provider and Radar preview suites.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
