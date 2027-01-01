---
id: TASK-78346
title: Separate persisted message tree queries from conversation reads
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78345
labels:
- refactor-2026-12-31
- phase-5a
- database
priority: medium
references:
- tldw_chatbook/DB/ChaChaNotes_DB.py
- Tests/DB/test_character_conversation_selected_branch_fts.py
- Tests/Chat/test_console_chat_store_tree.py
- Tests/Chat/test_console_chat_store_parent_persist.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/036-application-service-composition-lifecycle.md
- backlog/decisions/250-application-services-bundle.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tree reads have distinct ordering and visibility requirements. Keep them independently testable without moving the Console's live branch selection into the database.

Roadmap section 5A at dev 8a51e84cb6. Requires TASK-78345. Keep message-tree reads consistent with the established conversation query boundary.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The existing message-tree, root-page and latest-message query entry points delegate to a focused query owner. Their public arguments and result shape remain stable.
- [ ] #2 File-backed fixtures cover siblings, a deep branch, missing parents, deleted messages and empty conversations. Ordering, counts, ancestry and selected-branch FTS results match after reopen.
- [ ] #3 A rolled-back message addition cannot leak through latest-message or tree queries. A second connection observes only committed state.
- [ ] #4 No live branch policy, sync intent or mutation callback moves here. Prove both direct query and Console readback paths.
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
