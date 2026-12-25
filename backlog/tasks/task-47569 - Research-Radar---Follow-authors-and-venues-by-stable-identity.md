---
id: TASK-47569
title: Research Radar - Follow authors and venues by stable identity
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
updated_date: 2026-12-20 20:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Reduce name collisions when tracking a researcher or publication venue.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Preview disambiguates same-name authors and journals with identifiers and evidence. Ambiguity requires selection.
- [x] #2 Author, journal, institution and publication-type filters disclose unsupported constraints per provider and persist only confirmed choices.
- [x] #3 Fixtures cover affiliation changes and false positives without automatic identity reassignment.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Add bounded OpenAlex candidate lookup, explicit stable ID selection and provider-specific validation. Test namesakes and changed affiliations.

ADR required: yes
ADR path: backlog/decisions/433-research-radar-source-ownership.md
Reason: Extend the existing local Radar provider, privacy and persistence contract for Phase 2.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Extended ADR-433, RadarProfile and the shared preview dialog with explicit OpenAlex identity choices and publication types. Stored IDs survive affiliation changes. Fixtures and a keyboard pilot cover namesakes, unsupported providers and false matches from coauthors. Documented the external name lookup and selection workflow.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
