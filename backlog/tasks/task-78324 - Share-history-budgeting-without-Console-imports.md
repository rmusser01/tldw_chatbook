---
id: TASK-78324
title: Share history budgeting without Console imports
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- agents
priority: medium
references:
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Agents/run_log_eviction.py
- tldw_chatbook/Chat/console_history_budget.py
- Tests/Agents/test_agent_service.py
- Tests/Architecture/test_agents_chat_boundary.py
- Tests/Chat/test_console_history_budget.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The agent runner and log eviction import Console pruning and token calculations. Give both paths a shared lower-level calculation that consumes their actual budget inputs.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Identical histories and limits produce the same token counts, boundaries, retained messages and eviction decisions as the base in both consumers.
- [ ] #2 Cases cover an empty input, an exact fit, one item over the limit, tool exchanges and an oversized item. No orphaned tool result or change to log durability occurs.
- [ ] #3 Neither consumer imports Chat.console_history_budget at runtime. The shared calculation needs no app or provider process.
- [ ] #4 Retire both frozen pairs and prove that both actual call sites use the tested calculation. Existing history eviction policy is unchanged.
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
