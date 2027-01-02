---
id: TASK-78307
title: Give native reply progress and step events one per-run observer
status: To Do
created_date: 2027-01-01 05:45
dependencies:
- TASK-36951.3
labels:
- refactor-2026-12-31
- phase-2c
- agents
priority: high
references:
- tldw_chatbook/Chat/console_agent_preparation.py
- tldw_chatbook/Chat/console_agent_bridge.py
- Tests/Chat/test_console_agent_bridge.py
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
Progress, target resolution and step publication are closures inside native reply preparation. Their ordering and lifetime should be verifiable apart from plugin and child setup.

Roadmap section 2C at dev 8a51e84cb6. Requires TASK-36951.3. Keep the observer lifetime aligned with one immutable request.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 An observer constructed for one run can replay tool activity, resolved targets and steps without preparing another native reply. No callback needs a screen.
- [ ] #2 Interleaved primary and child events preserve run IDs, event order, usage and current progress owner. Events from a retired attempt cannot update the next attempt.
- [ ] #3 A throwing observer and a cancelled stream have the same failure and cleanup outcomes as the original path. A replay compares published events and final state with the base.
- [ ] #4 A real bridge test proves callbacks reach the new observer. Keep the immutable reply request from TASK-36951.3 unchanged.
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
