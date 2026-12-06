---
id: TASK-45341
title: Fleet wake progress-intake tasks are untracked, so Console disposal neither
  cancels nor joins their AgentRuns read
status: To Do
created_date: 2026-12-06 20:57
labels:
- follow-up
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
ConsoleFleetWakeCoordinator._schedule_progress_intake starts _intake_progress with loop.create_task and keeps no reference. Each one reads AgentRuns (progress_source_conversation) through a bare run_owned_db_call. dispose() cancels only _delivery_tasks, and runtime disposal joins only those, so an intake read in flight at quit can still hold its AgentRuns handle when disposal retires the file. Found while fixing TASK-44744; not reproduced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Console disposal ends or joins every in-flight progress-intake AgentRuns read before it retires AgentRuns
- [ ] #2 A test holds a progress intake inside its AgentRuns read when disposal starts, and is red without the fix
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
