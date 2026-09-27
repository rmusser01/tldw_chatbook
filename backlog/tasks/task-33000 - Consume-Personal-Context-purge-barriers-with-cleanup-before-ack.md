---
id: TASK-33000
title: Consume Personal Context purge barriers with cleanup-before-ack
status: In Progress
created_date: 2026-09-26 14:11
assignee:
- codex
labels:
- personal-context
- sync
- privacy
priority: high
references:
- backlog/decisions/102-personal-context-profile-authority-sync-and-encryption.md
- backlog/decisions/190-personal-context-purge-receipt-custody.md
- Docs/superpowers/specs/2026-08-28-unified-personal-context-profile-design.md
- Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md
updated_date: 2026-09-27 04:25
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Let a linked Chatbook safely receive server-confirmed Personal Context deletion, remove its local old-generation content and retained Sync copies, and acknowledge only after cleanup succeeds, without enabling ordinary ongoing sync.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Only authenticated home-authority purge barriers matching the exact server/account/dataset/device/profile binding and canonical integrity proof can start deletion; malformed, wrong-owner, stale and unsupported input cannot mutate local state.
- [ ] #2 Before destructive work, persist a content-free exact-barrier cleanup journal and a monotonic generation/write fence; duplicates and process restarts converge without outbox resurrection or automatic profile recreation.
- [ ] #3 Remove the bound profile's readable canonical content, key custody, staged envelopes, heads, conflicts and retry content through their owning services; preserve unrelated Notes/Chat data and unrelated server/account bindings.
- [ ] #4 Acknowledge the exact delivered personal_context.purge cursor with adapter version 1 only after every cleanup owner succeeds; key deletion failure and lost acknowledgement remain retryable without fetching content again.
- [ ] #5 An explicit Settings action reaches the control-only flow after activation loss; no ordinary Personal Context push/pull, new background egress, delete-everywhere initiation or ongoing-sync-v1 enablement is introduced.
- [ ] #6 Targeted adversarial, restart, interleaving, canary, transport and mounted-action tests verify the shipped path against the committed server contract; document boundaries and residual test/environment limitations.
- [x] #7 ADR check recorded and the receive-only implementation plan reviewed before runtime edits begin.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
Accepted plan/ADR-190: Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md. Stage1 complete d26d73add2; Stage2 authorized/InProgress. CustodyTASK33000.1complete25e599c2ed, journal/Sync-fenceTASK33000.2complete3c71058394, lifecycle/verifierTASK33000.3complete d12c9c23ac:454 targeted passes, three independent findings RED->GREEN, no new lint/security findings. Remaining Stage2: resolve/provision fixed durable registry before production bootstrap, mandatory production owner/generation/custody admission, canonical/draft fences and cleanup, key deletion and end-to-end recovery. Documented private-SQLite final-stat/pathname-open limitation remains; stronger hostile-source guarantees need a seam-level decision before rollout. Stages3-4NotStarted/unapproved; no production ACK/UI/coordinator or live cleanup. Parent runtime criteria remain unchecked.
<!-- SECTION:PLAN:END -->
## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
User approved creating an isolated worktree and writing the receive-only purge implementation plan. Branch codex/chatbook-personal-context-purge starts at origin/dev c4225b5d38896adb99e992efebeaa206090cdcce. Original dirty checkout and independent memory worktree remain untouched. Existing task search found no duplicate. Task-ID sweep across refs and registered worktrees reported 32959 before choosing explicit 33000.

Planning-only artifacts written and self-reviewed: Docs/superpowers/plans/2026-09-26-personal-context-purge-recovery.md and proposed backlog/decisions/190-personal-context-purge-receipt-custody.md. ADR sweep found max 189 across refs/worktrees before choosing 190. No product or test behavior files changed. The proposed control-only receipt protector cannot decrypt old profile or staging content.

Fresh adapter/dispatcher baseline at recorded dev base: 27 passed, 2 warnings, 33.27s, exit 0. Output /private/tmp/chatbook-purge-plan-baseline.log. Existing venv activated; PYTHONPATH points to this worktree and its vendored core. No dependencies installed.

Confirmed ACK endpoint /api/v1/sync/device-acknowledgments; schema/adapter 1. Plan preserves distinct server envelope identity, generation, transport revision, source device, receiving device, publication and delivered cursor. Existing client envelope model drops missing envelope_id/authority/application fields through extra=ignore.

Whitespace verification: git diff --check clean; git diff --no-index --check against /dev/null for each new document/task emitted no whitespace diagnostics (exit 1 denotes added-file differences, not a test failure). Only the plan, proposed ADR, and task record are untracked. Bandit is not applicable to this planning-only Markdown change; runtime security checks are required in the execution plan.

Awaiting requester review of plan/ADR and execution-method authorization. Every runtime stage is Not Started; all acceptance criteria remain unchecked. Ordinary ongoing sync remains v0. Server reference is local unpushed commit d47a545c4b, not a claim about origin/dev. No commit, push, PR, native UI verification, or cross-peer runtime verification performed in this planning step.
2026-09-26: Requester authorized corrections to plan and ADR following eleven review findings, plus follow-up review before continuing. Documentation-only corrections specify delayed key-activation serialization, BEGIN IMMEDIATE destination fences, owner-wide offline journal discovery without memory fallback, independent per-reference passphrase receipt custody, interview owner/session-key cleanup and legacy ambiguity policy, actual provider dispatch leases, database-level baseline-writer guards plus old-process stop/upgrade, raw strict control models/null-cursor pagination, checked FULL durability, pre-journal Removed attention/no ACK, and mandatory committed-journal authentication at destruction. Added eleven-item resolution map; actual-peer interoperability skip cannot satisfy rollout. Only plan, proposed ADR and this task touched; runtime unchanged. Independent read-only review requested and pending. Preliminary new-document whitespace checks emitted no diagnostics (no-index exit 1 denotes additions). No runtime tests/security verification claimed.
Independent read-only planning review found four additional gaps: direct adaptive-interview provider egress, passphrase bundle parent-directory synchronization, durable retained-binding custody inventory, and impossible held-worker schedules once admission locks are held. Verified all four against current owners and corrected plan/ADR: explicit synchronous interview dispatch lease and tests; reuse checked private atomic publication plus opt-in durable unlink including missing-file retries and failure gates; seal complete target references before any sweep and retain them through recovery; separate worker-before-admission rejection from inside-admission draining. Added existing key-protector/private-path regressions and security scope for touched Agents/Chat/Utils. Clarified installation-path-first discovery so new/stale caller profile IDs cannot hide a fence. Focused reviewer re-check pending. Still documentation only; stages Not Started, ADR Proposed, no runtime acceptance checked.
Final independent focused re-check completed: no remaining actionable planning findings; ready for requester review only, not runtime authorization or runtime safety proof. Verified five local Markdown links, 43 modification paths (existing or earlier-stage creates), four Not Started runtime stages and Proposed ADR status; checks exited 0. git diff --check clean; no-index whitespace checks of plan/ADR/task emitted no diagnostics (exit 1 indicates new-file additions). Only those three planning/tracking artifacts changed; original dirty checkout and independent memory worktree untouched. No runtime tests, Bandit (Markdown-only scope), native UI or real-peer tests performed in this correction turn. No commit/push/PR. All runtime acceptance criteria remain unchecked; next gate is requester review/acceptance of corrected plan/ADR and explicit execution authorization.
Requester explicitly accepted corrected plan/ADR-190 and authorized Stage 1 inline. Scope this turn is Stage 1 validation/control transport only; no local destruction, journal runtime, provider/UI changes or live cleanup. Existing isolated worktree verified at c4225b5d38896adb99e992efebeaa206090cdcce on codex/chatbook-personal-context-purge with only known planning artifacts. Backlog workflow re-read. Executing-plans/TDD loaded; targeted tests only per project instructions. Execution ledger initialized in plan-owned ignored .superpowers/sdd workspace. Ruling: plan uses Stage headings rather than Task headings required by task-start script; retain approved stage structure and record equivalent Stage 1 brief/BASE in ledger, rather than mutate skill scripts or shared plan semantics.
Stage 1 TDD: initial RED 117 failed / 18 passed (new interfaces missing, existing adapter green). Initial GREEN 181 passed / one existing from_config node failed; reproduced alone due raw_source_selection_changed under per-test config relocation. Applied existing bootstrap_profile marker to that exact real-provider test; it passed. Privacy canary RED exposed Pydantic echo of rejected input; strict public response models now hide supplied input in error strings. Expanded focused GREEN: 278 passed, exit 0, no pytest warnings after loading timeout plugin and using owned temp/cache paths. Bandit touched runtime scope: zero results, no errors, exit 0. Independent Stage 1 review pending. No cleanup/journal/UI runtime or production purge caller added.
Final boundary checks: new immutable models/new tests are Ruff-clean; legacy touched files retain exactly 783 BASE findings, no new lint findings. All new code ranges/new files pass Ruff format checks. Additional pagination RED: 4 malformed cursor strings accepted; fixed purge-only cursor syntax to numeric digits or current server base64url payload/signature shape, preserving valid opaque tokens and unchanged fallback cursors. Prior expanded run: 293 passed, 97% immutable-model coverage. Independent review found P2 ACK timestamp literal mismatch with actual server UTC normalization; verified source, added 5 RED cases, fixed typed ACK timestamp normalization before serialization, and all 5 GREEN. Naive/invalid times cannot send HTTP. Final combined run and focused reviewer re-check pending. No full-repo sweep, native UI or actual-peer interoperability proof.
Final combined Stage 1 verification: 298 passed, exit 0, no pytest warnings, 97% purge_models.py coverage; /private/tmp/chatbook-purge-stage1-final-review.log. Post-lint timestamp cases: 5 passed, exit 0. Bandit final touched runtime scope zero findings/errors. New files and new-code format ranges clean; legacy touched scope retains 783 BASE Ruff findings, no new findings. Exact link/captured context, raw strict numbers, real producer receipt identity, HMAC/publication, null/unchanged cursor fallback, generation jump and exact ACK tests pass. Reviewer focused re-check pending; no commit yet. Runtime acceptance criteria remain unchecked because full journal/owner cleanup/recovery/UI are later stages.
Independent focused Stage 1 re-review completed: no remaining actionable findings; timestamp P2 resolved and numeric/opaque/null/unchanged cursor compatibility confirmed. Ready to commit verified Stage 1 explicit scope. Production ACK remains private/uncomposed; no cleanup/journal/provider/UI runtime. Ordinary ongoing Personal Context sync remains v0. Stages 2-4 remain Not Started; broader runtime acceptance criteria remain unchecked.
Stage 1 implementation commit: d26d73add2 (feat(personal-context): validate purge control receipts (TASK-33000)), branch codex/chatbook-personal-context-purge. Review re-check has no remaining actionable Stage 1 findings. Plan now marks Stage 1 Complete; later stages unchanged Not Started. No push, PR, merge, production purge caller, live cleanup or ordinary ongoing sync activation. Original dirty checkout and independent memory worktree untouched. This closes only the approved Stage 1 checkpoint, not the whole task.
2026-09-26: user authorized Stage 2 with continue. Starting custody/durability foundation as a separate reviewable child unit from clean BASE 742dda098d. Stages 3-4 remain unapproved; no ACK/UI/coordinator or live user deletion. Stage 2 will remain In Progress until its journal, lifecycle and owner cleanup requirements are verified.
Stage2 custody checkpoint implemented/reviewed/committed25e599c2ed; childTASK-33000.1Done. Independent review3findings fixed/rechecked9passes. Final200passed/4nativeWindows skips31.37s/85%coverage. BASE comparison confirms20unchanged combined failures; standalone rawbackup55passes. No push/PR/merge/live-data deletion. ContinueStage2 with sealed journal and mandatory owner admission/fences; laterStage3ACK/UI andStage4rollout still not authorized.
Stage2control-statechildTASK33000.2complete before localcommit:373tests pass335.78s,93%journal/96%models/89%Sync coverage. Four independentreview findings fixed and focusedrechecked; no new Ruff/Bandit findings. Actual baseline9->10/held/reopened SQL writers guarded. Exact provenance on new heads; ambiguous legacy provenance remains conservatively closed and is not deletion authority. No live cleanup, keys/canonical/drafts swept, ACK/UI composition, push/PR/merge. Next approved Stage2 work: shared lifecycle and committed-journal verifier, then owner cleanup integrations. Parent criteria remainunchecked.
Stage 2 control-state implementation committed locally as3c71058394 (TASK-33000.2). Only child foundation is complete; Stage2 remains In Progress. Next: shared lifecycle and committed-journal verifier before owner cleanup. Original dirty checkout, memory worktree and server reference remain untouched. No push/PR/merge.
Stage2 lifecycle/verifier child TASK-33000.3 InProgress fromBASEb46b6ae7f8. Adds persistent canonical-path thread/process serialization and authenticated complete committed-journal proof. Opt-in Sync admission snapshot uses must-exist/query-only normalized schema10 without lazy initialization, migration or repair. Focused regression/review running. Production owners/bootstrap/custody/dispatch and cleanup remain unchanged; no ACK/UI/live deletion. Parent runtime criteria remain unchecked.
Lifecycle/verifier childTASK33000.3Done after454passed217.33s final regression (91%lifecycle/95%journal/90%Sync). Independent3findings each RED->GREEN; no new Ruff/Bandit findings. Forkchild teardown cannot unlock parent, pinned expected_identity reaches SQL admission, uncovered retained scope evidence blocks complete cleanup proof. Existing seam final-stat/pathname-open race remains explicit, not claimed fixed. No production owner/custody/dispatch/bootstrap composition or destruction; Stage2InProgress. Explicit local checkpoint commit follows; original dirty checkout/memory worktree/server reference unchanged.
Lifecycle/verifier implementation committed locally d12c9c23ac. ChildTASK33000.3Done, Stage2InProgress. Next approved work is production fixed-registry/durable-provisioning and owner/custody admission before canonical/draft/Sync cleanup and key deletion. No runtime source changes after final454passes. No push/PR/merge/live user-data operation.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->
## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
