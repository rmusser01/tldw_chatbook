---
id: TASK-78312
title: Separate continuation and terminal persistence from run setup
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78311
labels:
- refactor-2026-12-31
- phase-2c
- agents
priority: high
references:
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Agents/agent_runtime.py
- Tests/Agents/test_agent_step_incremental_persistence.py
- Tests/Agents/test_agent_service_on_step.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
The tail of AgentService._run_one owns continuation persistence alongside orchestration. A resumed or cancelled run must not commit the wrong continuation or duplicate a terminal step.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-78311. Finalization consumes the settled invocation result.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Continuation finalization is directly testable against a recording store for primary, child and resumed runs with persistent and ephemeral ownership.
- [ ] #2 The live service writes the same ordered steps, owner message, continuation target, outcome and terminal count as the base. Ephemeral runs produce no new durable checkpoint.
- [ ] #3 Failure before persistence, failure after a persisted step and cancellation leave a recoverable or explicitly failed run with no duplicate terminal publication on retry.
- [ ] #4 The loop footprint and runtime entry point stay unchanged. Compare the old and new orchestrator's direct dependencies and branches including any moved helpers.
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
