---
id: TASK-78309
title: Isolate plugin acquisition and unwind for native replies
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-78308
labels:
- refactor-2026-12-31
- phase-2c
- agents
priority: high
references:
- tldw_chatbook/Chat/console_agent_preparation.py
- tldw_chatbook/Chat/console_agent_bridge.py
- Tests/Chat/test_console_native_preparation.py
- Tests/Plugins/test_owned_hook_acceptance.py
documentation:
- Docs/superpowers/plans/2026-12-31-dev-refactoring-roadmap.md
- Docs/superpowers/qa/2026-12-31-refactoring-baseline.md
- backlog/decisions/230-console-send-preparation-and-io-ownership.md
- backlog/decisions/250-application-services-bundle.md
- backlog/decisions/336-console-turn-lifetime-and-navigation-boundary.md
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Plugin-root binding, actor context and terminal cleanup currently live alongside native reply preparation. Partial startup must leave the next attempt with no inherited context.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-78308. Plugin teardown must preserve the tested child completion order.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Plugin acquisition and retirement can be driven independently of progress and child observers. The reply entry point still reaches the same authorization and installation checks.
- [ ] #2 Failures before binding, between acquisitions and after actor entry unwind only acquired resources once in reverse order. The original error or cancellation remains observable.
- [ ] #3 Successful execution publishes the same terminal events and resets actor and root context. An immediately following run cannot see the previous plugin state.
- [ ] #4 Tests prove success, cancellation and partial failure through the bridge. Reconcile work touching this file in PRs #4051 and #4314 before moving callbacks.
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
