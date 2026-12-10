---
id: TASK-46107
title: 'Schedules Follow in Console shows the no-run tooltip while the run list is still loading'
status: To Do
assignee: []
created_date: '2026-12-10 23:00'
labels:
  - schedules
  - ux
dependencies:
  - TASK-46106
references:
  - tldw_chatbook/UI/Screens/scheduling/task_detail.py
  - tldw_chatbook/UI/Screens/scheduling/schedules_workbench.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
#schedules-follow-in-console composes disabled with the no-run tooltip (task_detail.py ~923-928). It keeps that tooltip until the mount's load_tasks worker applies the console context (schedules_workbench.py `_apply_console_context` ~2251 -> `_update_follow_button_state` ~2266 -> `set_follow_available`, task_detail.py ~1677). A load in progress therefore reads as "nothing to follow". The visible reason line #schedules-follow-why (~931), which keyboard users read instead of the tooltip (UX-073), stays blank for the same window. In TASK-44963's probe, an injected 1 s adapter delay held that state for the whole 1 s; the real-world duration has not been measured. It exists on dev today; the burn-down does not fix it. Changing the compose-time tooltip affects test_schedules_empty_state_reads_as_live_queue_with_recovery_path, which TASK-46106 makes wait for the load. Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 While the run list loads, both the Follow control's tooltip and its #schedules-follow-why line say the run list is loading
- [ ] #2 After a load that found no run, both read the no-run reason
- [ ] #3 A load that fails never leaves either one saying loading
- [ ] #4 A mounted test pins the loading, no-run and failed-load states, and a named mutation turns it red
<!-- AC:END -->
