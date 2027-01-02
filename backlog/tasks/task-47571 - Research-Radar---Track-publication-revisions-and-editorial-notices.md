---
id: TASK-47571
title: Research Radar - Track publication revisions and editorial notices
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
- TASK-47563
- TASK-47565
updated_date: 2026-12-20 20:15
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Surface meaningful changes to saved or followed works.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Explicit links preserve preprint, published, corrected and retracted records with source and date. Similarity alone never joins works.
- [x] #2 Replay emits one notice per change and metadata-only edits do not reset read state. A reader can inspect versions and open the original.
- [x] #3 A retraction remains visible on affected derived cards when available and never erases prior evidence.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Migrate the local and recovery catalogs together. Record explicit DOI relations and dated notices alongside observations. Test replay, read state, history and retained warnings.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local Radar provider, privacy and persistence contract for Phase 2.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-433 publication history and the v6 subscription and recovery migrations. Crossref DOI relations, OpenAlex retractions and arXiv versions retain original links, dates and evidence. Read opens history with v. SQLite and Textual tests cover replay, reviewed items, unrelated similar titles, preserved analysis, warnings and v5 rollback and recovery. Updated the architecture and user guides.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
