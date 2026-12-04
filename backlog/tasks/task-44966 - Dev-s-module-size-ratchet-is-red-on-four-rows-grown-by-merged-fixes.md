---
id: TASK-44966
title: 'Dev''s module size ratchet is red on four rows grown by merged fixes'
status: To Do
assignee: []
created_date: '2026-12-03 16:26'
labels:
  - ci
  - tests
dependencies: []
references:
  - Tests/Architecture/test_module_size_ratchet.py
priority: medium
---

## Description

<!-- SECTION:DESCRIPTION:BEGIN -->
Tests/Architecture/test_module_size_ratchet.py fails on dev a0005ed972 (2026-12-03) on four rows: Agents/agent_service.py 7,757 lines against a 7,751 row, DB/ChaChaNotes_DB.py 22,916 against 22,898, Notes/notes_sync_runtime.py 5,253 against 5,220, and Personal_Context/repository.py 5,003 against 4,997. pr-fast-lane runs it, so every PR's required gate is red until it is fixed (PR #3981's ci:full run, 2026-12-03). It exists on dev today; Roleplay frame B3 touches none of the four files and does not fix it. PR #3973 (open, with no task file) raises the four rows. Found during Roleplay frame B3 (TASK-33910.5, plan Docs/superpowers/plans/2026-11-26-roleplay-b3-keyboard-foundations.md).
<!-- SECTION:DESCRIPTION:END -->

## Acceptance Criteria
<!-- AC:BEGIN -->
- [ ] #1 The four rows pass on dev, each raised row carrying a dated comment that names the change that grew it (PR #3973 or its successor)
- [ ] #2 pr-fast-lane's module ratchet passes on the next dev PR run
<!-- AC:END -->
