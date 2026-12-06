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

The same grace has a second effect. A delivery's settlement (TASK-44744) is joined in a loop that absorbs every cancel, including disposal's re-cancel when the grace runs out. A settlement still running then goes on to start further AgentRuns calls (read_attempt, snapshot, then complete_wake or a pause) after disposal has retired AgentRuns. No handle leaks, because the store reopens a connection and the owned call closes it, but AgentRuns writes land after disposal reported retirement, and retirement is more likely to be refused.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 When a cancelled wake delivery's AgentRuns call outlasts the shutdown grace, quit either retires AgentRuns after that call ends or reports the abandoned call with its owner named
- [ ] #2 A test holds a delivery's AgentRuns call past the grace and pins the chosen behaviour
- [ ] #3 No AgentRuns call that a wake delivery's settlement starts begins after disposal has retired AgentRuns, and a test pins it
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
