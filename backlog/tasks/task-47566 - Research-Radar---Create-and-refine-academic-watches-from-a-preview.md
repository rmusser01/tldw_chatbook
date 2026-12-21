---
id: TASK-47566
title: Research Radar - Create and refine academic watches from a preview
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
dependencies:
- TASK-47559
- TASK-47562
- TASK-47565
updated_date: 2026-12-20 19:50
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Give researchers an explicit path from a local question to a monitored source.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 From Watchlists and a supported local research query users can inspect editable search terms, exclusions, provider coverage, cadence and example matches.
- [x] #2 Cancel leaves no subscription. Confirm attaches one source to the chosen list. Changing scope requires a fresh preview and server context never silently becomes local.
- [x] #3 Keyboard pilot covers create, edit, pause and return to Read. Document external data flow and how to stop checks.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Build a shared keyboard dialog from both local entrances. Gate saving on a current preview. Test opt-in, cancellation, edit and pause.

ADR required: yes
ADR path: backlog/decisions/418-research-radar-source-ownership.md
Reason: Implement the provider and storage boundaries in ADR-418 with existing scheduling and briefing clocks under ADR-407.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Added the shared local Radar dialog to Sources and Research Runs under ADR-418. Review gates activation and membership, and edits invalidate previews. Keyboard pilots exercise cancellation, creation, editing, pausing, returning to Read and server exclusion. Updated the user guide and rebuilt token-based styles.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
