---
id: TASK-45340
title: Console disposal abandons a wake delivery whose AgentRuns call outlasts the
  3 s shutdown grace
status: To Do
created_date: 2026-12-06 20:57
labels:
- follow-up
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Since TASK-44744 a cancelled wake delivery (and its review admission) ends only after the AgentRuns call it awaits has returned. Console runtime disposal still bounds its drain of those deliveries by CONSOLE_RUNTIME_SHUTDOWN_GRACE_SECONDS (3 s). A call that outlasts the grace is still running when disposal moves on, so AgentRuns retirement is refused and only logged (ADR225), and the handle stays open until the process exits. Decide whether quit should wait for owned finite AgentRuns calls past the grace, or report the abandoned call by owner.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a cancelled wake delivery's AgentRuns call outlasts the shutdown grace, quit either retires AgentRuns after that call ends or reports the abandoned call with its owner named
- [ ] #2 A test holds a delivery's AgentRuns call past the grace and pins the chosen behaviour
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
