---
id: TASK-45834
title: Count console_tool_costs as timing-dependent at ui-ready
status: To Do
assignee: []
created_date: '2026-12-10 23:37'
labels:
  - follow-up
  - boot-budget
dependencies: []
priority: low
references:
  - Tests/Performance/test_ui_ready_module_census.py
  - tldw_chatbook/UI/Console_Modules/context_spend.py
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
`tldw_chatbook.console_tool_costs` has been imported on an executor thread since 6910cfc495 (`context_spend.py::_tool_costs_job`, 2026-11-23). Measurements so far:
- local macOS warm boots: resident at `_ui_ready` in 1 of 4;
- CI census logs: resident in 0 of 24.

If Linux ever imports it before ready, the census reads 1043 against its pin of 1042 (TASK-45800) and goes red for no product reason. TASK-41512's `TIMING_DEPENDENT_AT_READY` is the existing treatment for such modules.
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The ui-ready census gives the same count whether or not console_tool_costs is resident at ready
- [ ] #2 The census still goes red when a module that is not timing-dependent is added at ready
<!-- AC:END -->
