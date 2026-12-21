---
id: TASK-47563
title: Research Radar - Resolve publication identity across repeated collections
status: Done
assignee:
- '@codex'
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: high
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
dependencies: []
updated_date: 2026-12-20 18:23
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prevent repeated alerts while preserving provider evidence.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 DOI URL, case and whitespace variants converge. Missing DOI falls back to a namespaced stable ID. A later DOI bridges the same provider record.
- [x] #2 Conflicting identifiers and similar titles remain reviewable without automatic merges. Versions and provider provenance survive replay.
- [x] #3 SQLite replay and rollback tests preserve separate source review states and shared aliases.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Test alias bridges and conflicts. Persist observations and item links transactionally. Exercise replay and cleanup.

ADR required: yes
ADR path: backlog/decisions/418-research-radar-source-ownership.md
Reason: Provider and data ownership follow ADR-418.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented DOI and provider alias resolution in DB/research_radar.py and the shared v5 migration under ADR-418. Replay preserves source-local review links, late DOI bridges retain evidence and inconsistent claims remain separate. Verified SQLite rollback, source deletion and shared publication survival in Tests/DB/test_radar.py.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
