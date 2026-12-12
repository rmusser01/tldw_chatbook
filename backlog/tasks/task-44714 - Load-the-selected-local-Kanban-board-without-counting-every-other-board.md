---
id: TASK-44714
title: Load the selected local Kanban board without counting every other board
status: Done
assignee:
  - '@codex'
created_date: '2026-12-03 01:37'
updated_date: '2026-12-12 23:52'
labels:
  - code-audit
dependencies: []
references:
  - 'tldw_chatbook/UI/Kanban/kanban_board_screen.py:251'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:229'
  - 'tldw_chatbook/Kanban_Interop/local_kanban_service.py:401'
  - Tests/Kanban/test_kanban_board.py
documentation:
  - Docs/Development/codebase-audit.md
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Remote dev cc4b278db5f5 · audit kanban-open (P2).

F9’s default snapshot asks for up to 100 boards and consumes only boards[0]. With B=100 boards and a single card/list on the selected board, SQLite traced 205 SELECTs, 200 of them list/card count queries. This adds 2B queries within the 100-board cap on each open.

Select the first board directly or use a lightweight one-row projection. Keep public board summaries accurate for callers displaying their counts.

Related work and boundaries

ADR-237. PRs #3883 and #3860 address namespaces/agent tools, not this loader.

Evidence locations

- tldw_chatbook/UI/Kanban/kanban_board_screen.py:251
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:229
- tldw_chatbook/Kanban_Interop/local_kanban_service.py:401
- Tests/Kanban/test_kanban_board.py
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [x] #1 F9 opens the same board in the same order and still renders its lists and cards, including the empty-board state.
- [x] #2 For fixed selected-board content, increasing the unrelated board count from 1 to 100 adds no count queries or rows converted for the default snapshot.
- [x] #3 Ordinary paginated board listing still provides correct counts.
<!-- AC:END -->

## Implementation Plan

<!-- SECTION:PLAN:BEGIN -->
ADR required: no
ADR path: backlog/decisions/237-kanban-board-port-and-data-ownership.md
Reason: Restore the existing public behavior and ownership contract identified in the audit.

1. Reproduce the triggering behavior through tldw_chatbook/UI/Kanban/kanban_board_screen.py and add or run the focused regression before modifying production code.
2. Select the first board directly or use a lightweight one-row projection. Keep public board summaries accurate for callers displaying their counts.
3. Verify the affected public callers and edge cases with the focused tests, including this acceptance outcome: Ordinary paginated board listing still provides correct counts.
4. Review the patch and publish the fix against dev with verification evidence.
<!-- SECTION:PLAN:END -->

## Implementation Notes

<!-- SECTION:NOTES:BEGIN -->
All 37 Kanban screen and local-service tests passed. Increasing unrelated boards from one to 100 now causes zero additional board-count queries, down from 196. [Implementation PR #3931](https://github.com/rmusser01/tldw_chatbook/pull/3931).

On December 12, 2026, verified the fix delivered by [#4002](https://github.com/rmusser01/tldw_chatbook/pull/4002) on [dev at abf3c256bf](https://github.com/rmusser01/tldw_chatbook/commit/abf3c256bf6d59cde568090daac2b0a7768e85e0). Focused regression checks passed in `Tests/Kanban/test_kanban_board.py`. No new ADR is needed for this status update. The implementation plan retains the original ADR reference.
<!-- SECTION:NOTES:END -->
