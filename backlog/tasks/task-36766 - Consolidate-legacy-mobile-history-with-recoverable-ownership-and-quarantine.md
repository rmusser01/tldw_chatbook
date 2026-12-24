---
id: TASK-36766
title: Consolidate legacy mobile history with recoverable ownership and quarantine
status: Done
created_date: 2026-10-25 17:39
dependencies:
- TASK-36759
- TASK-36764
- TASK-36765
labels:
- console
- web-server
- mobile
- adr-244
priority: high
documentation:
- Docs/superpowers/plans/2026-10-25-shared-console-mobile-supervision-implementation.md
- Docs/superpowers/specs/2026-10-25-shared-console-mobile-supervision-design.md
- backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md
updated_date: 2026-12-03 22:35
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Preserve existing mobile conversations, workspaces and run history in canonical Console stores without duplicate imports, lost restrictions or automatic execution of imported work.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 One reviewed claim binds a physical legacy source and fingerprint to admitted destination resources across configurations; another configuration cannot re-import or redirect the same source.
- [x] #2 Journaled per-owner transactions preserve mapped conversations, message branches, settings, workspaces, exclusions, run trees, steps and referenced artifacts; each committed batch carries its own idempotency evidence.
- [x] #3 All imported automatic-work, goal, wake/chat-start and result-delivery authority remains quarantined across startup and journal recovery, including completed undelivered results, while truthful run statuses and delivery stamps are preserved.
- [x] #4 Interruption fences writes until resume or rollback of the same operation; verified cutover enables canonical use, retains originals and coherent recovery copies, and never overwrites newer post-cutover data with a stale backup.
- [x] #5 Repeated, empty and conflicting imports are verified without duplicates; native recovery, history reading and a new manual turn do not release old imported execution authority.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/244-shared-console-ownership-and-mobile-supervision.md
Reason: Direct implementation of approved source-addressed recoverable consolidation, per-owner mappings and imported-authority quarantine.

1. Establish physical legacy source discovery, read-only preview, and incompatible-preview preflight (`Backup_Recovery/profile_paths.py`, `mobile_consolidation.py`, `DB/mobile_preview_lineage.py`).
2. Implement exclusive ADR-126 maintenance admission, two-partition capture (legacy source + canonical rollback), and journaled temp-inode creation for missing optional targets.
3. Ship file-backed migrations to installed heads (ChaChaNotes v101, Workspaces v16, AgentRuns v32/v33) with exact legacy catalog support (Chat v81–92, Workspace v8–10, AgentRuns v24–25), batch receipts, and immutable `mobile_import_authority_holds`.
4. Implement all-owner preflight, reader retirement before writes, atomic per-owner commits, imported `agents.history` custody, SafetyCopy preservation of unchanged builtin artwork and empty default history dirs, and receipt-first resume/rollback (`consolidate-mobile`, `recover`).
5. Gate all automatic-work, Goal, wake, chain, workspace-binding, and Notes startup consumers against imported authority while allowing read-only inspection, explicit checkpoint `Discard`, and eligible Goal `Remove payloads`.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented under ADR-244 and ADR-126 across `Backup_Recovery/mobile_*.py`, `DB/mobile_*.py`, and migrations `chachanotes_v100_to_v101_mobile_consolidation.sql`, `workspaces_v15_to_v16_mobile_consolidation.sql`, `agent_runs_v31_to_v32_console_command_receipts.sql`, and `agent_runs_v32_to_v33_mobile_consolidation.sql`.

The v101 and v16 migrations follow the existing sync histories. Captured traces read the attachment layout from the original database stamp. Legacy rows receive no new sync bindings or links.

Key boundaries preserved:
- Read-only preflight refuses incompatible unmerged preview stamps before writer initialization while leaving main and existing WAL files intact.
- Populated detached traces without a proved original conversation, `post_dispatch_promoted` voice calls, unresolved physical Git/worktree dependencies, and populated unsupported source portrait/review/prompt-mixin history refuse before writes.
- Cumulative allowances bound consolidation (`4 GiB` public coordinator / `16 MiB` native proof child / `64 MiB` ordinary `require_mobile_cutover` observer with live read-only completion checks).
- Imported execution holds remain immutable across restarts, manual turns, explicit checkpoint `Discard`, and eligible Goal `Remove payloads`.
<!-- SECTION:NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->
Legacy mobile consolidation, receipt-first recovery/rollback, read-only cutover verification, and immutable imported-authority quarantine are implemented and verified by the `Tests/Backup_Recovery/test_mobile_*` and `Tests/DB/test_mobile_*` suites. See `Docs/superpowers/qa/2026-10-25-shared-console-mobile-supervision/README.md` for verified scope and release boundaries.
<!-- SECTION:FINAL_SUMMARY:END -->
