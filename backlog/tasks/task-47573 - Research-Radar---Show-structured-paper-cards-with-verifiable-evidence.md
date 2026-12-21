---
id: TASK-47573
title: Research Radar - Show structured paper cards with verifiable evidence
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
- backlog/decisions/418-research-radar-source-ownership.md
dependencies:
- TASK-47572
updated_date: 2026-12-20 20:39
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let readers distinguish reported results from interpretation.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Cards identify question, method, sample, findings and limitations with resolvable passages and input scope. Missing facts stay unknown.
- [x] #2 Title-only, abstract, permitted full text, malformed output and fabricated passage fixtures prevent unsupported claims being presented as verified.
- [x] #3 Cards label inference and opportunity separately and open cited material. A briefing can use ready cards without waiting for analysis.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Validate direct quotations against the bounded evidence snapshot and bind them to the item version. Surface scope, interpretation and sources in Read and include ready evidence in briefing prompts. Test malformed output and changed inputs.

ADR required: yes
ADR path: backlog/decisions/418-research-radar-source-ownership.md
Reason: Extend the existing local evidence, privacy and storage contract under ADR-418.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Implemented ADR-418 in radar_cards.py, radar_analysis.py, radar_details.py and briefing preparation. Cards locate exact passages in authorized input, separate interpretations and open the selected source. Ready evidence is read without dispatch. Unattempted legacy jobs adopt the new key on first dispatch. Tested permission, malformed output, source changes, recovery, citation navigation and briefing behavior.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
