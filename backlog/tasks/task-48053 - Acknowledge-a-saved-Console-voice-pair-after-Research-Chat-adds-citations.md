---
id: TASK-48053
title: Acknowledge a saved Console voice pair after Research Chat adds citations
status: In Progress
created_date: 2026-12-20 22:58
assignee:
- '@codex'
labels:
- console
- voice
updated_date: 2026-12-20 23:07
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CodeRabbit on #4307 identified a lost acknowledgement on dev after #4250. A subsequent citation must preserve proof of a completed voice save without authorizing replay of the frozen pair.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 An exact durable pair with only later assistant citations is reported as saved in protected recovery after a lost acknowledgement.
- [x] #2 No stale publication, trace import, duplicate writes or changes to the citation occur on recovery or retry.
- [x] #3 Unchanged retries still reconcile and incomplete or conflicting records still fail closed. Cover these boundaries with targeted tests.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the lost acknowledgement with a real SQLite commit, a later Research Chat citation and the Console promotion owner.
2. Confirm the original pair and receipt only after the existing identity, revision, mark and leaf checks. Keep proof of the save separate from permission to publish or import a trace. Keep recovery protected through retry and rebranch.
3. Test ordinary retries and conflicting sidecars, run the focused voice and architecture checks, and verify repository preflight.

ADR required: no
ADR path: backlog/decisions/338-low-latency-speculative-duplex-voice-pipeline.md
Reason: Apply ADR-338 exact retry and protected recovery alongside ADR-400 passive citation ownership. Clarify the existing decision without changing storage, the child protocol or publication rights.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ChatPersistenceService verifies both original messages, semantic revisions, terminal marks and the active leaf before acknowledging an assistant citation as the only additional data. Other sidecars still fail closed. VoicePromotionOwner retains that receipt in protected recovery, separate from any publishable commit. Retry and rebranch return the saved outcome without touching either owner. Explicit discard releases only the local lease.

Clarified ADR-338 alongside ADR-400. No new ADR, storage format or voice transport change. The service size ceiling dropped from 4,229 to 4,227 lines.

A real workspace citation written after a successful SQLite commit reproduced the generic error on dev. All 64 focused promotion, race, citation, locator and size checks and nine persistence checks passed after the fix. The latter include five controls for conflicting data. Both repository Ruff gates passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
