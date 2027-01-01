---
id: TASK-78340
title: Route individual character lookups through the character read owner
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78339
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- Tests/DB/test_character_cards_paging.py
- Tests/ChaChaNotesDB/test_character_persona_runtime_parity.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Keep point lookups consistent with pages while preserving legacy return shapes and failure behavior.

Roadmap section 5A at dev 8a51e84cb6. Requires TASK-78339. Use the owner proven by the first paged read.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Single-character lookups use the existing character read owner. Public names, return types, absent-result semantics and errors match the base.
- [ ] #2 Tests compare page and direct lookups for Unicode names, missing identifiers, active and soft-deleted characters and legacy optional fields.
- [ ] #3 A read inside an outer transaction sees its pending update and returns to the original value after rollback. No hidden commit or new connection appears.
- [ ] #4 A controlled bad result from the read owner fails the public facade test. Runtime persona resolution and paging still agree.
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
