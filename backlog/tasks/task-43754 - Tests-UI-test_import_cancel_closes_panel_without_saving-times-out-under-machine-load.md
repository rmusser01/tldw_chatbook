---
id: TASK-43754
title: "Tests/UI test_import_cancel_closes_panel_without_saving times out under machine load"
status: To Do
assignee: []
created_date: '2026-12-03 08:16'
updated_date: '2026-12-03 08:16'
labels:
- follow-up
- tests
- flaky
- ui
priority: low
references:
- Tests/UI/test_mcp_workbench.py
dependencies: []
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Seen in PR #3859's local gate (dev b6af34c6f1) at a load average of about 28: `Tests/UI/test_mcp_workbench.py::test_import_cancel_closes_panel_without_saving` failed with "No nodes match '#mcp-import-cancel'". It passed 3 of 3 alone on the same tree. Recorded in review round 1 of TASK-33621.209 (2026-12-01).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The test waits for the import panel's Cancel button before pressing it, or its cause under load is named with evidence
- [ ] #2 It passes in a gate at a load average of about 30
<!-- AC:END -->
