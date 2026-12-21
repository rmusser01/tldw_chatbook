---
id: TASK-47579
title: Research Radar - Maintain a reviewable literature synthesis and open questions
status: Done
created_date: 2026-12-20 17:15
labels:
- research-radar
- watchlists
priority: medium
references:
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/418-research-radar-source-ownership.md
dependencies:
- TASK-47577
assignee:
- '@codex'
updated_date: 2026-12-20 21:06
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Turn changes in the selected corpus into a useful ongoing review.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 A draft groups cited additions by research question and labels inferred opportunities and gaps as hypotheses limited to reviewed material.
- [x] #2 Users can inspect differences, accept selected changes or discard them. Concurrent note edits prevent silent replacement.
- [x] #3 Replay, missing sources and correction fixtures preserve history and link back to evidence. No automatic edits to user notes.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Draft cited additions and hypotheses by question from explicitly reviewed papers. Present selectable additions against a chosen workspace note. Recheck membership, source digests and expected note version before explicit append. Verify discard, replay, missing evidence, corrections and conflicts.

ADR required: yes
ADR path: backlog/decisions/418-research-radar-source-ownership.md
Reason: Extend ADR-418 with workspace authority, review storage and explicit note acceptance.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Under ADR-418, radar_synthesis.py builds an in-memory diff by question with citations, hypotheses and correction warnings. The review dialog appends only chosen additions through the canonical versioned Notes adapter. Stable reference markers prevent replay. SQLite and keyboard checks cover discard, scientific notation, provenance, conflicts, correction, missing sources and selective acceptance. Updated the user guide and design spec.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
