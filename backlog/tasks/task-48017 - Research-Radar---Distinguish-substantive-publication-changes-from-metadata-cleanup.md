---
id: TASK-48017
title: Research Radar - Distinguish substantive publication changes from metadata
  cleanup
status: Done
created_date: 2026-12-20 21:13
labels:
- research-radar
- watchlists
- radar-audit
- phase-2
priority: medium
references:
- Docs/superpowers/qa/2026-12-20-research-radar-audit.md
- Docs/superpowers/specs/2026-12-20-research-radar-design.md
- backlog/decisions/433-research-radar-source-ownership.md
- tldw_chatbook/DB/research_radar.py
- tldw_chatbook/Subscriptions/radar_collection.py
- tldw_chatbook/DB/migrations/subscriptions_v4_to_v5_research_radar.sql
dependencies:
- TASK-47563
- TASK-47571
assignee:
- '@codex'
updated_date: 2026-12-20 22:39
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Observation conflicts only fill a missing item link. The reader hash represents work ID and version. A revised abstract behind the same provider ID, DOI and version has no separate evidence fingerprint. arXiv versions are parsed but unversioned updates are lost.

[Phase 2 audit finding](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#task-48017) · Code gap

- `tldw_chatbook/DB/research_radar.py` · lines 148–213
- `tldw_chatbook/Subscriptions/radar_collection.py` · lines 164–184,214–248
- `tldw_chatbook/DB/migrations/subscriptions_v4_to_v5_research_radar.sql` · lines 23–36
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Each accepted observation can be traced to its retrieval time, provider identity, version, URL and content fingerprint. Existing rows with missing information remain explicitly unknown.
- [x] #2 A meaningful evidence change under a stable ID is reviewable with prior provenance and invalidates dependent current claims. Harmless formatting or link cleanup does not reset read state.
- [x] #3 SQLite fixtures cover replay, late DOI unification, metadata-only changes and one substantive change without duplicate events across lists.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: [ADR-419](../decisions/419-radar-evidence-revisions.md)
Reason: Extends [ADR-433](../decisions/433-research-radar-source-ownership.md) for private revision history and the conditions for using current claims.

Apply the v9 receipt migration to native and recovery databases. Exercise retrieval, replay, DOI unification, cleanup and substantive changes with SQLite.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
SubscriptionsDB v9 and the backup recovery adapter use subscriptions_v8_to_v9_radar_evidence.sql. radar_collection.py and radar_history.py persist retrieval evidence in the source transaction, retain previous text, preserve reading decisions and share a change event across equivalent provider updates. Tests exercise native and recovery upgrades, unknown legacy fingerprints, delayed DOI assignment, cleanup, replay and deletion.

[ADR-419](../decisions/419-radar-evidence-revisions.md) extends [ADR-433](../decisions/433-research-radar-source-ownership.md). See Tests/Subscriptions/test_radar_revisions.py and the [verification record](../../Docs/superpowers/qa/2026-12-20-research-radar-audit.md#verification-after-task-48016-through-task-48020) for the targeted tests, serial rerun and existing static findings.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
