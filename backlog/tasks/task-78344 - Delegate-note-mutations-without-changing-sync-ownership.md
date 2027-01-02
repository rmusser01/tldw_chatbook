---
id: TASK-78344
title: Delegate note mutations without changing sync ownership
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78343
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/Notes/notes_sync_authority.py
- Tests/DB/test_fts_soft_delete_index_witness.py
- Tests/ChaChaNotesDB/test_note_hard_delete.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The note record write boundary must honor versioning, journaling and search visibility when a caller controls the outer transaction.

Roadmap section 5A at dev 8a51e84cb6. Requires TASK-78343. Compare mutation visibility through the stable note read path.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Create, update, soft-delete and restore use the same narrow record owner with unchanged public results and optimistic locking. Existing sync authority and permanent deletion policy are preserved.
- [ ] #2 A stale writer and an exception after the row update leave search, links, revision and sync evidence consistent with the committed version.
- [ ] #3 Direct and facade tests use a file-backed reopen and an outer rollback. The existing note sync path still surfaces a both-sides edit for review.
- [ ] #4 No migration, new file write, private transaction manager or second journal is introduced. Reverting delegation remains data-neutral.
<!-- AC:END -->

## Implementation Notes

<!-- SECTION:IMPLEMENTATION_NOTES:BEGIN -->

<!-- SECTION:IMPLEMENTATION_NOTES:END -->

## Final Summary

<!-- SECTION:FINAL_SUMMARY:BEGIN -->

<!-- SECTION:FINAL_SUMMARY:END -->

## Definition of Done
<!-- DOD:BEGIN -->
<!-- DOD:END -->
