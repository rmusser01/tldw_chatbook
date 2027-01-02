---
id: TASK-78310
title: Separate per-run schema discovery from AgentService orchestration
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-2c
- agents
priority: high
references:
- tldw_chatbook/Agents/agent_service.py
- tldw_chatbook/Agents/agent_runtime.py
- tldw_chatbook/Agents/agent_run_tools.py
- Tests/Agents/test_agent_loop_load_dedupe.py
- Tests/Agents/test_agent_service.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tool discovery and schema loading still live inside the large run orchestrator. They must preserve disclosure state and enforce the exact tool set advertised for each turn. Preserve the already extracted agent loop and run-tool owners from TASK-36950.

Roadmap section 2C at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Discovery and loading are testable against a recording catalog without starting a provider. The existing LoopDeps entry points are used by real runs.
- [ ] #2 Initial, repeated and deferred loads preserve schema order, deduplication, alias and refusal behavior. An unoffered tool cannot appear through a second lookup.
- [ ] #3 Two runs with different permissions have independent disclosure sets and budgets. Parent and child projections agree with the base.
- [ ] #4 Loop import footprint stays within the existing guard. The loop phases and fleet/log tools delivered by TASK-36950 remain in place.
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
