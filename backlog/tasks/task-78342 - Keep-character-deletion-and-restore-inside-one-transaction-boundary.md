---
id: TASK-78342
title: Keep character deletion and restore inside one transaction boundary
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78341
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- Tests/DB/test_fts_soft_delete_index_witness.py
- Tests/DB/test_semantic_guard_transaction_boundaries.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The remaining character mutations must preserve the distinction between soft deletion, restoration and explicit permanent removal.

Roadmap section 5A at dev 8a51e84cb6. Requires TASK-78341. Exercise deletion with the same version and transaction controls as updates.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The existing facade delegates character deletion and restoration with unchanged validation, authorization, return values and conflict handling. A soft delete never becomes a permanent delete.
- [ ] #2 After delete and reopen, direct reads, paging and search have the existing visibility. Restore returns exactly the expected rows, associations and search results.
- [ ] #3 An interrupted or stale delete or restore produces no partial mutation, unexpected version increment or duplicate sync event. An outer rollback preserves the original graph.
- [ ] #4 Temporary SQLite fixtures cover related conversations, repeated requests and any separately supported permanent delete semantics. No retained user data needs a rollback migration.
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
