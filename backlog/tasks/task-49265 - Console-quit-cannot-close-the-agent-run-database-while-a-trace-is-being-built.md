---
id: TASK-49265
title: Console quit cannot close the agent run database while a trace is being built
status: To Do
assignee: []
created_date: '2026-12-25 18:45'
updated_date: '2026-12-25 18:45'
labels:
  - console
dependencies: []
references:
  - tldw_chatbook/UI/Console_Modules/review_selection.py
  - tldw_chatbook/UI/Screens/trajectory_screen.py
  - tldw_chatbook/UI/Console_Modules/view_workers.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Opening a trace, and the live rebuilds of an open trace, read the agent run database on a thread that quit neither cancels nor waits for (worker groups `trajectory-launch` and `trajectory-live`). Quitting during one leaves that database open until the process ends, which the app only logs. In a test it is a clean-up error, `sqlite_retirement_incomplete:AgentRuns`. TASK-49264 fixed the same fault for the run-log reads. This one was found by reading the code and has not been reproduced.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 Quitting while a trace is being opened waits for its read, then closes the agent run database
- [ ] #2 Quitting while an open trace is rebuilding waits for its read, then closes the agent run database
- [ ] #3 A closing Console starts no new trace read
- [ ] #4 A test holds each read during quit and fails without the fix
<!-- AC:END -->
