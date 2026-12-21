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
updated_date: 2026-12-21 00:29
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
- [x] #4 Both Console voice handoffs distinguish saved recovery from unconfirmed recovery, with no receipt data crossing into audio and no publication authority.
- [x] #5 Mismatched persistence results cannot confirm a save, publish a pair or authorize trace import.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
1. Reproduce the lost acknowledgement with a real SQLite commit, a later Research Chat citation and the Console promotion owner.
2. Confirm the original pair and receipt only after the existing identity, revision, mark and leaf checks. Keep proof of the save separate from permission to publish or import a trace. Keep recovery protected through retry and rebranch.
3. Test ordinary retries and conflicting sidecars, run the focused voice and architecture checks, and verify repository preflight.

ADR required: no
ADR path: backlog/decisions/338-low-latency-speculative-duplex-voice-pipeline.md
Reason: Apply ADR-338 exact retry and protected recovery alongside ADR-400 passive citation ownership. Clarify the existing decision without changing storage, the child protocol or publication rights.
Review follow-up on #4316
1. Exercise the in-process adapter, isolated terminal record and coordinator with a confirmed save in recovery and an unconfirmed control.
2. Project a single saved_recovery category in both paths. Keep the receipt parent-local and retain the existing publication and pending-draft rules.
3. Check both handoffs, the protocol and persistence boundaries, then rerun lint, preflight and PR checks.

ADR required: yes
ADR path: backlog/decisions/338-low-latency-speculative-duplex-voice-pipeline.md
Reason: Amend the existing voice isolation contract for one additional terminal category. No new owner or data payload.
4. Verify the returned destination, leaf and promotion identities before retaining the receipt. Test immediate and retried results.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
ChatPersistenceService verifies both original messages, semantic revisions, terminal marks and the active leaf before acknowledging an assistant citation as the only additional data. Other sidecars still fail closed. VoicePromotionOwner retains that receipt in protected recovery, separate from any publishable commit. Retry and rebranch return the saved outcome without touching either owner. Explicit discard releases only the local lease.

Clarified ADR-338 alongside ADR-400. No new ADR, storage format or voice transport change. The service size ceiling dropped from 4,229 to 4,227 lines.

A real workspace citation written after a successful SQLite commit reproduced the generic error on dev. All 64 focused promotion, race, citation, locator and size checks and nine persistence checks passed after the fix. The latter include five controls for conflicting data. Both repository Ruff gates passed.
PR #4316 review follow-up. Both Console adapters now read the same terminal disposition from VoicePromotionOutcome. The coordinator retains saved_recovery in its snapshot and only promoted authorizes normal continuation. The isolated terminal record carries a category without a receipt, promotion ID or content. This amends the terminal categories in ADR-338 while retaining its parent authority and protected draft rules.

The new isolated test initially received generic recovery for a confirmed save. All 436 targeted tests passed with the local voice AEC component built in an isolated directory. These cover the synchronous and asynchronous adapter, the encoded terminal record, pending speech, promotion races, process imports and the SQLite citation regression. Both Ruff gates, formatting and repository preflight passed.
Both immediate and retried foreign receipt results incorrectly reported saved recovery in ten cases. The owner and store now share destination and identity validation. A mismatched receipt can no longer authorize acknowledgement or trace import. All 68 promotion and race tests passed.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
