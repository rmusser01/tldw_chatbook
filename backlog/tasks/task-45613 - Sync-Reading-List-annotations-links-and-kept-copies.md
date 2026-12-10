---
id: TASK-45613
title: Sync Reading List annotations, links, searches and kept copies
status: To Do
labels:
- sync
- reading-list
---

Extend the verified bookmark exchange through both native Collections owners. Companion work is tracked in tldw_server TASK-16152. [Contract, examples and branch prerequisites](../../Docs/Development/Reading-List-sync.md)

## Acceptance criteria

- [ ] Map highlights and saved searches, preserve unknown clauses and anchors, and round-trip exact annotations through the ordinary readers.
- [ ] Persist missing Note and Media relationships by scoped portable identity. Reconcile them when their targets arrive. Show conflicts and provide explicit adoption for a populated library.
- [ ] Restore an explicitly kept copy from verified bytes through the native offline store, including retries after interruption, quota refusal and corrupt bytes. A remote propagation request for permanent deletion requires separate confirmation and durable recovery coverage.
- [ ] Verify all of those cases with two file-backed Chatbook libraries and the authenticated companion, including concurrent native edits on both sides, a missing linked Note and an offline restart.
- [ ] Retain the legacy named collection archive qualification for soft-deleted containers and missing or unknown membership types.
