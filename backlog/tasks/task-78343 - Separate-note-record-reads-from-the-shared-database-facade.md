---
id: TASK-78343
title: Separate note record reads from the shared database facade
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/Notes/notes_organization_repository.py
- tldw_chatbook/Notes/notes_replica_repository.py
- Tests/Library/test_library_notes_tree_paging.py
- Tests/ChaChaNotesDB/test_chachanotes_db_properties.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Note readback and page selection need a narrow database owner. Preserve Notes sync, organization, folder and replica repositories and the existing Library worker boundary.

Roadmap section 5A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Map existing owners before moving only the still-inline note read and page operations. A public caller and a direct read test return equivalent record shapes and missing-item behavior.
- [ ] #2 Folder, keyword, active scope and soft-delete filters preserve page order and visibility across reopen. A rolled-back note change cannot leak to a new reader.
- [ ] #3 Checks exercise the caller's current transaction and the existing paginated Library route. No new connection is opened per row or count.
- [ ] #4 TASK-41806 retains worker and count ownership. No change to conflict review, file notes, sync journals, notes write policy or schema is included.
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
