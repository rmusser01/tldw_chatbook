---
id: TASK-47577
title: Research Radar - Compare papers with explicitly scoped Library evidence
status: Done
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: medium
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
dependencies:
- TASK-47573
assignee:
- '@codex'
updated_date: 2026-12-20 21:05
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Explain what a paper adds to a selected local collection.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Users choose allowed notes and media and see the model destination before comparison. Denial and revoked access exclude content and stale results.
- [x] #2 Cited output separates overlap, possible novelty and missing evidence. Offline or unavailable retrieval produces a clear fallback.
- [x] #3 Tests prove cross-workspace isolation, source deletion handling and no automatic writes to saved materials.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Use named local Research Workspace membership and canonical note and media readers. Show the on-device retrieval model and exact scope before consent. Bind cited overlap, possible novelty and missing evidence to live source fingerprints. Test denial, changes, deletion and offline behavior.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend ADR-433 with workspace authority, review storage and explicit note acceptance.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Extended ADR-433 and the Watchlists guide. Added radar_review.py and a review dialog launched from local Runs. Canonical workspace owners enforce scoped membership and explicit approval for on-device RAG chunk retrieval. No remote comparison or saved Library excerpts. SQLite and keyboard tests cover selective reads, revocation during retrieval, changed owners, deletion and unavailable retrieval.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
