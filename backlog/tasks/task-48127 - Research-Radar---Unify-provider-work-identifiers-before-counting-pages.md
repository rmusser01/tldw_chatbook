---
id: TASK-48127
title: Research Radar - Unify provider work identifiers before counting pages
status: Done
created_date: 2026-12-21 03:58
labels:
- research-radar
- watchlists
- radar-reaudit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/radar.py
- tldw_chatbook/Research_Interop/academic_providers.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/DB/research_radar.py
assignee:
- '@codex'
updated_date: 2026-12-21 16:14
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
A short OpenAlex ID and the corresponding URL can count as two works without a DOI. An arXiv URL with a query suffix can also bypass revision overlap detection.

[Audit evidence and reuse guidance](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#task-48127)
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Equivalent OpenAlex IDs occupy one work and cannot establish page progress twice. Unsupported or ambiguous arXiv forms cannot count as distinct work solely because of URL decoration.
- [x] #2 Within-page and resumed cross-page repeats keep the prior bound and can recover. Across windows, genuine versions and original links remain accessible without resetting reading decisions or silently merging conflicting aliases.
- [x] #3 Use real dated adapters with a common landing URL, no DOI, canonical and short IDs, malformed IDs, restart and distinct-work controls. Compare provider keys with the server monitoring examples.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing source, recovery and evidence rules without changing ownership or schema.

Test provider forms in real adapter pages and saved watches. Share canonical keys for work and page checks, preserve legacy links and decisions, reject conflicts and test restart. Compare with server fingerprints.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Aligned OpenAlex page identity with server monitoring, validated dated adapter identifiers and reused existing aliases in research_radar.py. radar_collection.py replays incompatible continuations and retains split aliases for review. Added real adapter, direct observation, restart, reading history and server contract tests.

[ADR-433](../decisions/433-research-radar-source-ownership.md) and [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-cross-project-reaudit.md#verification-for-tasks-48124-through-48128).
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
