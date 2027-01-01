---
id: TASK-78341
title: Isolate character creation and versioned updates
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78340
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- Tests/DB/test_semantic_guard_transaction_boundaries.py
- Tests/ChaChaNotesDB/test_chachanotes_db_properties.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Make insert and update behavior independently testable without changing public APIs or the ownership of multi-table transactions.

Roadmap section 5A at dev 8a51e84cb6. Requires TASK-78340. Use the direct read owner to verify insert and update visibility.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Existing add_character_card and update_character_card callers receive identical IDs, version changes and conflict or validation errors through the focused owner.
- [ ] #2 Real SQLite tests force a competing update on a second connection and a failure after the first write. No partial row, duplicate sync evidence or orphaned search record survives.
- [ ] #3 An outer rollback reverses the complete change. The successful path can be read back from a fresh connection with matching semantic revision and FTS state where applicable.
- [ ] #4 No additional transaction manager, migration or commit is introduced. Coordinate the existing store-kernel work in TASK-33132 and TASK-34905.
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
