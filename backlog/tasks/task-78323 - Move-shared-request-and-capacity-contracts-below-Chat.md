---
id: TASK-78323
title: Move shared request and capacity contracts below Chat
status: To Do
created_date: 2027-01-01 05:45
labels:
- refactor-2026-12-31
- phase-3
- agents
priority: medium
references:
- tldw_chatbook/Agents/agent_request_execution.py
- tldw_chatbook/Agents/first_request_window.py
- tldw_chatbook/Agents/code_review_history.py
- tldw_chatbook/Chat/console_prepared_request.py
- tldw_chatbook/LLM_Calls/LLM_API_Calls.py
- Tests/Agents/test_first_request_window_honest_plan.py
- Tests/Architecture/test_agents_chat_boundary.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/097-boot-budget-ratchets.md
- backlog/decisions/179-generic-hosted-provider-engine-and-preset-registry.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Prepared provider requests, cache boundaries, generation metadata and request capacity are used by lower-level agent and provider code through Console modules.

Roadmap section 3 at dev 8a51e84cb6. No prerequisite task. Recheck current callers and open PRs before taking this slice.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Agent execution, first-request planning, code review and the general provider handler can consume shared request values without importing a Console implementation.
- [ ] #2 Compare capacity, safety margin, cache boundaries and thinking keys on empty, near-limit, over-limit and resumed requests. Type identity and serialization survive existing supported imports.
- [ ] #3 The contract imports no UI, DB, HTTP or application config modules. A fresh-process dependency test detects any new higher-layer import.
- [ ] #4 Reduce affected frozen Console pairs and verify the same provider payload reaches a recording handler. Keep the internal reply request in TASK-36951.3 separate.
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
