---
id: TASK-78326
title: Make remaining run metadata independent of Console types
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- agents
priority: medium
references:
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Agents/automatic_work_runtime.py
- tldw_chatbook/Agents/code_review_store.py
- Tests/Architecture/test_agents_chat_boundary.py
- Tests/Agents/test_agent_service.py
- tldw_chatbook/Chat/console_trace_service.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Run error identity, goal iteration authorization and review scratch ownership are still obtained from Console modules by the Agents layer. These are the remaining three peer relationships outside provider, history and tool work.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The existing trace persistence error is caught consistently across the boundary. Goal iteration checks retain their original identity and refusal behavior.
- [ ] #2 Review scratch acquisition and cleanup use an explicit existing capability. The scratch lifetime and ownership rules stay unchanged across success, failure and cancellation.
- [ ] #3 Retire only the remaining dependencies on console_trace_service, console_goal_runs and console_scratch_space. Inventory any other live consumer before changing an import path.
- [ ] #4 A test exercises each through its production caller. None loads the Console implementations through an alias or a new back-edge.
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
