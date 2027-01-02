---
id: TASK-78311
title: Extract the run-scoped tool invocation boundary
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78310
labels:
- refactor-2026-12-31
- phase-2c
- agents
priority: high
references:
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Agents/agent_run_tools.py
- Tests/Agents/test_agent_runtime_tool_validation.py
- Tests/Agents/test_agent_service_review_containment.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
AgentService mixes selection of disclosed tools with invocation, approval and result publication. Review and cancellation behavior must remain observable at the invocation boundary.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-78310. Only the per-run disclosure owner can establish the offered tool set.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The existing invocation callback delegates to one testable owner using the same run identity, disclosed tools, budget, hooks and approval context.
- [ ] #2 An unoffered, refused or invalid call invokes no tool. A permitted call invokes the selected implementation once with the expected arguments and budget charge.
- [ ] #3 Cancellation during approval and tool exceptions retain their terminal classification and run-log association. Primary and child calls cannot leak approval state.
- [ ] #4 Service and loop tests cover the real invocation callback. Workflow eligibility fixes remain with TASK-34100.5.3.3.1 and are not bundled into this extraction.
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
