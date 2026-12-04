---
id: TASK-44965
title: 'Tools hub embed test flakes under load when the MCP rail Select''s overlay is gone'
status: To Do
assignee: []
created_date: '2026-12-03 16:26'
labels:
  - tests
  - flaky
dependencies: []
references:
  - Tests/UI/test_destination_shells.py
priority: low
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_destination_shells.py::test_tools_hub_embeds_mcp_workbench fails under xdist load with NoMatches for the SelectOverlay of Select(id='mcp-rail-source'), in a private-profile child. It passed alone (5 of 5 on both arms) and in the xdist replay on both arms in Roleplay frame B3's Task 0 census (2026-11-30) and Task 3 census. It exists on dev today; B3 does not touch the MCP hub and does not fix it. Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The cause is named in the notes with the run evidence that shows it
- [ ] #2 The test passes in 30 consecutive runs under -n 8, and still fails when the hub does not embed the workbench
<!-- AC:END -->
