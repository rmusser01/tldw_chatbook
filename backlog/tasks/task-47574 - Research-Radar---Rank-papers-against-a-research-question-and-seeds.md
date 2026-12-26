---
id: TASK-47574
title: Research Radar - Rank papers against a research question and seeds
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
- TASK-47566
updated_date: 2026-12-20 20:40
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Help users triage beyond literal keywords.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Optional semantic ranking explains matched terms and user-selected seed similarity. Explicit exclusions win and scores never silently discard candidates.
- [x] #2 Without embeddings or consent the deterministic ranking works offline. A held-out fixture reports precision at ten and known-paper recall versus the keyword baseline.
- [x] #3 Users can inspect lower-ranked discoveries and preview related citations and suggested query expansions before changing the profile.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Rank stored candidates with explained terms, selected seeds and opt-in local semantic similarity. Add an exploration view with citation and query previews. Measure a frozen labeled corpus against keyword ordering.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local evidence, privacy and storage contract under ADR-433.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-433 local ordering in radar_ranking.py and radar_explore.py with term and seed explanations, optional local latent semantic indexing, exclusion checks and offline fallback. Collection retains bounded OpenAlex references for preview. On 20 held-out titles the top ten included 6 of 12 relevant papers for keywords and 7 with a seed in both modes. Recorded the fixture and limitations in the design spec. Verified the Runs launcher and keyboard flow.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
