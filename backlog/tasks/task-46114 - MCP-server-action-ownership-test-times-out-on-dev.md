---
id: TASK-46114
title: 'MCP server-action ownership test times out on dev'
status: To Do
assignee: []
created_date: '2026-12-11 01:30'
labels:
  - mcp
  - tests
dependencies: []
references:
  - Tests/UI/test_mcp_server_action_ownership.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/UI/test_mcp_server_action_ownership.py::test_server_toolbar_and_confirmation_are_fully_visible fails in all 4 of its parameter sets on dev 2fc70869d4 with a child TimeoutError at :218 (.worktrees/.b3-fu/d1/mcp-ownership-dev.log, 2026-12-10), so the toolbar and confirmation visibility it pins is unchecked. It exists on dev today; the B3 follow-up burn-down does not fix it (TASK-41905's MCP disarm guard leaves it identical). Found during the B3 follow-up burn-down (Roleplay frame B3, TASK-33910.5; ledger .worktrees/.b3-fu/ledger.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The timeout's cause is named in the notes with the run evidence that shows it (product regression or test drift)
- [ ] #2 All four parameter sets pass alone and under -n 4, and still fail when the visibility they pin breaks (named mutation)
<!-- AC:END -->
