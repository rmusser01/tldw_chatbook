---
id: TASK-78357
title: Group backup SQLite authorization decisions by operation
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-6c
- database
priority: medium
references:
- tldw_chatbook/Backup_Recovery/sqlite_validation.py
- Tests/Backup_Recovery/test_sqlite_validation.py
- Tests/DB/test_private_sqlite_inventory.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/126-complete-local-backup-and-recovery.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The backup validator has one very large authorization method. Make its existing read decisions reviewable without changing which databases or operations are admitted.

Roadmap section 6C at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Record representative existing accepted, denied and unsupported action combinations for the validator, including table, column, source and database context.
- [ ] #2 The existing entry point delegates cohesive decision groups and returns the same SQLite authorization result for every fixture. Unrecognized actions keep their original restrictive default.
- [ ] #3 A fixture that changes a protected decision fails the equivalence check. Backup validation through the production entry point has the same outcome and error handling.
- [ ] #4 Keep policy, schemas, connection ownership and the shared validator consolidation in TASK-32808.11 separate. No new operation or bypass is authorized.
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
