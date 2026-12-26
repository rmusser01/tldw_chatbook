---
id: TASK-48007
title: Research Radar - Keep legacy arXiv identifiers distinct from journal DOIs
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-1
priority: high
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/Research_Interop/academic_providers.py
- tldw_chatbook/DB/research_radar.py
dependencies:
- TASK-47563
- TASK-47571
assignee:
- '@codex'
updated_date: 2026-12-20 21:48
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The arXiv DOI helper returned 10.48550/arxiv.hep-th for both hep-th/9901001v1 and hep-th/9901002v1. Two scripted checks associated both records with item 1.

[Phase 1 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48007) · Reproduced

- `tldw_chatbook/Research_Interop/academic_providers.py` · lines 62,164–170,263–296
- `tldw_chatbook/DB/research_radar.py` · lines 164–204
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The two legacy records yield distinct works and reader items. Modern IDs, version suffixes and replay retain their expected identities.
- [x] #2 A provider-derived preprint DOI and an explicit journal DOI remain distinguishable and link only on explicit evidence. An unparseable ID cannot mint a partial DOI.
- [x] #3 Previously conflated rows are detected and surfaced for safe repair without silently reassigning user decisions or deleting evidence.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: [ADR-433](../decisions/433-research-radar-source-ownership.md)
Reason: Implements the existing local source, identity and coverage rules within the current storage and provider boundaries.

Check the server discovery gateway contract. Test full arXiv identifiers and explicit DOI links. Expose historical collisions through existing review storage without rewriting evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
Aligned academic_providers with the tldw_server discovery gateway arXiv ID grammar. Retained the local preprint DOI and linked explicit journal DOIs through radar_history. RadarStore exposes old collisions without moving decisions. Verified two separate legacy items, versions, replay and both server gateway XML fixtures offline.

[ADR-433](../decisions/433-research-radar-source-ownership.md) applies. Updated Docs/Architecture/subscriptions-watchlists.md and Docs/User_Guide/watchlists.md. Verification included Tests/Subscriptions/test_radar_audit.py, 275 passing targeted tests, Ruff lint and formatting, and git diff --check.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
