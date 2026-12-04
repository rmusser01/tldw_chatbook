---
id: TASK-44196
title: Skip rebuilding folder membership results that Notes sync discards
status: Done
created_date: 2026-12-02 17:05
priority: medium
references:
- tldw_chatbook/Notes/notes_sync_executor.py
- tldw_chatbook/Notes/notes_sync_authority.py
- tldw_chatbook/Notes/notes_scope_service.py
- tldw_chatbook/Notes/note_folder_repository.py
updated_date: 2026-12-02 19:27
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Audit finding NTS-05 on 23b402e74f47f5f5377f5829dd376da8396a945c.

Sync a folder with many files. Each operation reconciles the folder’s full desired membership, then the repository selects and hydrates every active member just to return it. Applying N first-time files constructs N(N+1)/2 return models that the authority immediately discards. This work shares a transaction with membership convergence.

Reached through Changed Notes file → NotesSyncExecutor → NotesScopeSyncAuthority.reconcile_managed_memberships → NotesScopeService → LocalNoteFolderRepository. Affected code is NotesSyncExecutor._advance_new (notes_sync_executor.py:3719) and _advance (4508), LocalNoteFolderRepository._reconcile_managed_pairs (note_folder_repository.py:1797).

Evidence (measured). notes-member-probe.py used the same growing desired sets as the live executor and a fresh real ChaChaNotes SQLite DB per run. For 16/32/64/128/256 new files the repository returned 136/528/2,080/8,256/32,896 models. Three-run medians for the membership stage alone were 7.95/19.19/38.57/98.38/316.94 ms. Reconciliation and SQL are included; timing is not exclusively model creation.

Smallest improvement. Provide a convergence-only path for the sync authority that omits the final SELECT and result hydration. Preserve the complete-set reconciliation invariant and callers that consume the resulting member rows.

Related work. Searched reconcile_managed_memberships, reconcile_note_folder_owner_memberships, _reconcile_managed_pairs, hydrated membership rows, per-file membership and read-all queries. Done TASK-21129 narrows device-binding projections and moves work off the UI thread. Done TASK-21532 covers device-store binding reads. Neither covers the folder repository’s discarded results.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 The executor’s convergence-only path builds zero result models and issues no return-only SELECT as folder membership grows.
- [x] #2 Normal add, remove, stale owner membership cleanup, crash/resume, and public callers that inspect returned membership rows retain their behavior.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/059-notes-folder-import-and-device-local-sync-ownership.md and backlog/decisions/073-notes-sync-round-trip-and-interoperability-constraints.md
Reason: preserve existing review, one-time import, managed membership, and source authority contracts.
1. Count return-only SELECTs and hydrated models from the sync authority using real SQLite.
2. Allow convergence without return rows while preserving default public and organization-journal behavior.
3. Verify complete-set membership, cleanup, retries, crash recovery and multi-size results.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->
The Notes sync authority requests convergence without the final result projection. The same SQLite transaction still validates and converges the complete managed set, cleans stale rows and journals real effective-union changes. Ordinary repository/service callers retain their previous row-producing contract. The production-path regression initially hydrated 27 models in four calls; it now records zero models and no return-only SELECT while verifying stale rows and public return values. The original 16/32/64/128/256-file benchmark returned 0 rows at every size (previously up to 32,896). Scoped executor, service, repository, recovery, organization, discovery and watcher suites passed, with Windows-only sharing tests and a filesystem-controlled inode test skipped. Existing three Ruff diagnostics match dev; git diff --check passes. ADR-059/073 apply.
<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
