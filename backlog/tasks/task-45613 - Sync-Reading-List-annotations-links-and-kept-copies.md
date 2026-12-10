---
id: TASK-45613
title: Sync Reading List annotations, links, searches and kept copies
status: Done
assignee:
  - '@codex'
created_date: '2026-12-10T16:09:30Z'
updated_date: '2026-12-10T19:25:16Z'
labels:
  - sync
  - reading-list
dependencies: []
---

Extend the verified bookmark exchange through both native Collections owners. Companion work is tracked in tldw_server TASK-16152. [Contract, examples and branch prerequisites](../../Docs/Development/Reading-List-sync.md)

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 Map highlights and saved searches, preserve unknown clauses and anchors, and round-trip exact annotations through the ordinary readers.
- [x] #2 Persist missing Note and Media relationships by scoped portable identity. Reconcile them when their targets arrive. Show conflicts and provide explicit adoption for a populated library.
- [x] #3 Restore an explicitly kept copy from verified bytes through the native offline store, including retries after interruption, quota refusal and corrupt bytes. A remote propagation request for permanent deletion requires separate confirmation and durable recovery coverage.
- [x] #4 Verify all of those cases with two file-backed Chatbook libraries and the authenticated companion, including concurrent native edits on both sides, a missing linked Note and an offline restart.
- [x] #5 Retain the legacy named collection archive qualification for soft-deleted containers and missing or unknown membership types.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: yes
ADR path: backlog/decisions/379-reading-list-content-sync.md
Reason: native child identities, per-device selection, reviewed conflicts and verified archive custody.
Implement the paired plan in Chatbook Docs/superpowers/plans/2026-12-10-reading-list-content.md. Verify native edits, ordinary reads, pending dependencies, concurrent changes, offline restart, and byte integrity through both products.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
Implemented separately confirmed Reading List content in Settings. The native Collections library exchanges annotations, saved searches, scoped Note and Media links and explicitly kept files. A populated URL collision and concurrent edits can be reviewed against both observed versions. Unsupported clauses and missing targets remain intact across restart. File installation verifies size and SHA-256, respects quota and preserves the previous readable copy during retry.

Six cross-product scenarios passed against the authenticated companion, including two file-backed clients, ordinary readers, edits from each side, offline restart, historical archive selection and a removed home article whose annotation and bytes remained on the device. The legacy named collection export fixture also passed, including a deleted container, unknown memberships and missing targets. The final targeted Chatbook owner, migration, backup, UI and exchange run passed 160 cases. This work introduces no cross-device permanent erase for Reading List content.

[ADR-379](../decisions/379-reading-list-content-sync.md) · [Reading List guide](../../Docs/Development/Reading-List-sync.md) · [Paired scenarios](../../Tests/Sync_Interop/test_reading_content_live.py)
<!-- SECTION:NOTES:END -->
