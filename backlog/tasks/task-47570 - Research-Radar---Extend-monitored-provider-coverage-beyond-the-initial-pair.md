---
id: TASK-47570
title: Research Radar - Extend monitored provider coverage beyond the initial pair
status: Done
assignee:
- '@codex'
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: medium
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
dependencies:
- TASK-47565
updated_date: 2026-12-20 20:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Expose remaining existing academic adapters only where their coverage is honest.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A tested capability matrix covers Semantic Scholar, Crossref, PubMed, bioRxiv, medRxiv, Zenodo, Figshare and OSF. Each has a supported monitoring mode or a visible reason for exclusion.
- [x] #2 Contract fixtures prove bounds, pagination or explicit snapshot limits, credentials and failure isolation for every enabled adapter.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Add a capability matrix, dated Crossref pages and visible exclusions. Test exact requests, bounds, malformed responses and credential handling.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local Radar provider, privacy and persistence contract for Phase 2.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added dated Crossref monitoring and an explicit capability matrix in Research_Interop and the Radar dialog under ADR-433. Seven adapters remain interactive with visible limitations. Request fixtures exercise date and offset bounds, provider isolation and absence of inherited credentials. Updated the operating guide.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
