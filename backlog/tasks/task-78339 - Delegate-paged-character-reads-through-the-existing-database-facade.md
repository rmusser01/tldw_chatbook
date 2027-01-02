---
id: TASK-78339
title: Delegate paged character reads through the existing database facade
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- tldw_chatbook/DB/learning_repository.py
- Tests/DB/test_character_cards_paging.py
- Tests/ChaChaNotesDB/test_learning_repository_transactions.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
CharactersRAGDB still mixes character reads with many unrelated aggregates. Start with a read-only paging boundary and keep the existing transaction and connection owner. Check PR #4673 for overlapping legacy database changes.

Roadmap section 5A at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 One focused character read owner serves the existing public page API. It borrows the current DB context and can be exercised independently through real SQLite.
- [ ] #2 A fixture with tied sort keys, multiple clients, hidden rows and deleted characters produces the same page order, boundaries and empty results as the facade on the base.
- [ ] #3 A caller inside an uncommitted transaction sees its own pending rows. Another connection sees only committed rows. No new connection or commit is issued by delegation.
- [ ] #4 Page tests prove the facade invokes that owner. No schema, migration, paging policy, shared transaction kernel or backup registration change is included.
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
