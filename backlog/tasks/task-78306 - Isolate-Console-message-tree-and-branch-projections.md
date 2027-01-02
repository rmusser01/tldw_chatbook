---
id: TASK-78306
title: Isolate Console message tree and branch projections
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78304
labels:
- refactor-2026-12-31
- phase-2b
- console
priority: medium
references:
- tldw_chatbook/Chat/console_chat_store.py
- Tests/Chat/test_console_chat_store_tree.py
- Tests/Chat/test_console_chat_store_sibling.py
- Tests/Chat/test_console_chat_store_parent_persist.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
- backlog/decisions/345-console-run-hooks.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Selection, sibling lookup and rendering projections make the store difficult to exercise without unrelated mutation state. Limit this change to deriving views of an existing tree.

Roadmap section 2B at dev 8a51e84cb6. Requires TASK-78304. Use the same store snapshot boundary already proven for recovery reads.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Projection behavior is testable with root, fork, sibling, empty, deleted and missing-parent examples without starting a runtime.
- [ ] #2 Selected paths, message ordering, visible counts and branch IDs match the base before and after persistence. Repeating a read cannot mutate branch state.
- [ ] #3 A concurrent late reply is projected under the originating branch. Selection changes and durable writes still go through their existing store owner.
- [ ] #4 Tree, sibling and parent persistence tests use the extracted path. The change does not implement separate branch-switch UX fixes.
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
